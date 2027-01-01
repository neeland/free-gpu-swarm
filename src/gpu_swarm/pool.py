"""A pool: one control plane that any GPU on the internet can join.

Every other part of gpu-swarm *pushes* work onto a machine it started. A pool
works the other way round. Each machine runs one outbound-only agent::

    gpu-swarm agent --pool you/my-pool

and the agent *pulls* work. That makes the way in the same for every kind of
machine: a Kaggle or Colab notebook, a RunPod or Vast.ai container, an AWS box
started by SkyPilot, a university Slurm node, a friend's gaming PC, your
laptop. No inbound ports, SSH or VPN, only HTTPS to the Hugging Face Hub
(or a shared ``file:///`` directory for tests).

State is one file, ``pool.json``, in the pool repo, written with the same
compare-and-swap commits as the rest of gpu-swarm::

    agents  {name: platform, gpus, mem, labels, status idle|busy|left, task,
             last_seen, session end, $/h}
    tasks   {id: argv (a gpu-swarm command, or a shell line), replicas,
             requirements, status open|closed, runs {agent: status, rc, t}}

A task with ``replicas="all"`` runs once on every agent that matches it, now
or later. That is how one DiLoCo run (``launch ... --target you/run``) or one
work queue (``map work you/job``) grows to cover every GPU that joins. A task
with ``replicas=N`` runs on N agents at a time and is retried on another agent
if one dies.

Agents heartbeat every ``heartbeat_s`` (every heartbeat is a commit, so keep it
in minutes for big pools). An agent that misses ~3 heartbeats counts as gone:
its running replicas are freed for someone else. Closing a task makes every
agent running it stop the process at its next heartbeat. ``drain`` makes agents
finish their current task and exit, so paid machines stop billing.
"""

from __future__ import annotations

import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from typing import Callable

from . import platforms
from .jobs import _NOOP, _cas
from .store import open_store

POOL_FILE = "pool.json"
DEFAULT_HEARTBEAT_S = 120.0


def _store(target: str):
    return open_store(target, state_file=POOL_FILE)


def _empty() -> dict:
    return {"kind": "pool", "created_at": time.time(), "drain": False, "agents": {}, "tasks": {}}


def _ensure(st: dict) -> dict:
    if not st:
        st.update(_empty())
    st.setdefault("agents", {})
    st.setdefault("tasks", {})
    st.setdefault("drain", False)
    return st


def read(target: str) -> dict:
    return _ensure(dict(_store(target).read().state or {}))


def alive(agent: dict, now: float, heartbeat_s: float | None = None) -> bool:
    if agent.get("status") == "left":
        return False
    hb = float(heartbeat_s or agent.get("heartbeat_s") or DEFAULT_HEARTBEAT_S)
    return now - agent.get("last_seen", 0) <= 3 * hb + 60


# ---------------------------------------------------------------- requirements

def matches(agent: dict, require: dict | None) -> tuple[bool, str]:
    """Does this agent satisfy a task's requirements? Returns (ok, reason)."""
    r = require or {}
    n = int(agent.get("gpu_count") or 0)
    if r.get("min_gpus") and n < int(r["min_gpus"]):
        return False, f"needs {r['min_gpus']} GPUs, has {n}"
    if n == 0 and not r.get("cpu_ok"):
        return False, "needs a GPU"
    mem = agent.get("mem_gb") or []
    if r.get("min_mem_gb") and (not mem or min(mem) < float(r["min_mem_gb"])):
        return False, f"needs {r['min_mem_gb']} GB per GPU"
    if r.get("platforms") and agent.get("platform") not in r["platforms"]:
        return False, f"platform {agent.get('platform')} not in {r['platforms']}"
    want = set(r.get("labels") or [])
    if want and not want.issubset(set(agent.get("labels") or [])):
        return False, f"missing labels {sorted(want - set(agent.get('labels') or []))}"
    names = r.get("gpu_names")
    if names and not any(any(w.lower() in g.lower() for w in names) for g in agent.get("gpus") or []):
        return False, f"gpu not one of {names}"
    if r.get("max_usd_per_hour") is not None and float(agent.get("usd_per_hour") or 0) > float(r["max_usd_per_hour"]):
        return False, "too expensive"
    return True, ""


def _active_runs(task: dict, agents: dict, now: float) -> int:
    n = 0
    for name, run in task.get("runs", {}).items():
        if run["status"] == "done":
            n += 1
        elif run["status"] == "running" and alive(agents.get(name, {}), now):
            n += 1
    return n


def claimable(task: dict, agent_name: str, agent: dict, agents: dict, now: float) -> bool:
    if task.get("status") != "open":
        return False
    ok, _ = matches(agent, task.get("require"))
    if not ok:
        return False
    run = task.get("runs", {}).get(agent_name)
    if run and run["status"] in ("running", "done"):
        return False
    if run and run["status"] == "failed" and run.get("attempts", 1) >= int(task.get("max_attempts", 2)):
        return False
    reps = task.get("replicas", "all")
    if reps == "all":
        return True
    return _active_runs(task, agents, now) < int(reps)


def next_task(st: dict, agent_name: str, now: float) -> str | None:
    agent = st["agents"].get(agent_name, {})
    open_ = sorted(((t.get("priority", 0), t.get("created_at", 0), tid) for tid, t in st["tasks"].items()
                    if claimable(t, agent_name, agent, st["agents"], now)), key=lambda x: (-x[0], x[1]))
    return open_[0][2] if open_ else None


# ---------------------------------------------------------------- admin API

def create(target: str) -> str:
    store = _store(target)

    def mutate(st):
        if st.get("kind") == "pool":
            return _NOOP
        _ensure(st)
        return True

    _cas(store, mutate, message="pool: create")
    return store.url


def submit(target: str, args: list[str] | None = None, shell: str | None = None, replicas="all",
           require: dict | None = None, name: str | None = None, max_attempts: int = 2,
           priority: int = 0) -> str:
    """Add a task. ``args`` is a gpu-swarm argv; ``shell`` a shell line. Returns the task id."""
    if bool(args) == bool(shell):
        raise ValueError("give exactly one of args (a gpu-swarm command) or shell")
    if replicas != "all":
        replicas = int(replicas)
        if replicas < 1:
            raise ValueError("replicas must be >= 1 or 'all'")
    tid = name or f"t-{uuid.uuid4().hex[:8]}"

    def mutate(st):
        _ensure(st)
        if tid in st["tasks"]:
            raise ValueError(f"task {tid} already exists")
        st["tasks"][tid] = {"args": list(args) if args else None, "shell": shell, "replicas": replicas,
                            "require": require or {}, "status": "open", "created_at": time.time(),
                            "max_attempts": int(max_attempts), "priority": int(priority), "runs": {}}
        return tid

    res, _ = _cas(_store(target), mutate, message=f"pool: submit {tid}")
    return res


def close(target: str, tid: str) -> bool:
    def mutate(st):
        t = _ensure(st)["tasks"].get(tid)
        if not t or t["status"] == "closed":
            return _NOOP
        t["status"] = "closed"
        t["closed_at"] = time.time()
        return True

    res, _ = _cas(_store(target), mutate, message=f"pool: close {tid}")
    return bool(res)


def set_drain(target: str, value: bool) -> None:
    def mutate(st):
        _ensure(st)
        if st["drain"] == value:
            return _NOOP
        st["drain"] = value
        return True

    _cas(_store(target), mutate, message=f"pool: drain={value}")


def prune(target: str) -> int:
    """Mark silent agents as left and free their running replicas."""
    def mutate(st):
        _ensure(st)
        now, n = time.time(), 0
        for name, a in st["agents"].items():
            if a.get("status") != "left" and not alive(a, now):
                a["status"] = "left"
                a["left_reason"] = "heartbeat lost"
                n += 1
                for t in st["tasks"].values():
                    run = t.get("runs", {}).get(name)
                    if run and run["status"] == "running":
                        run.update(status="failed", rc=None, error="agent lost", ended_at=now)
        return n if n else _NOOP

    res, _ = _cas(_store(target), mutate, message="pool: prune silent agents")
    return res or 0


def summary(st: dict, now: float | None = None) -> dict:
    now = now or time.time()
    agents = [a for a in st.get("agents", {}).values() if alive(a, now)]
    return {
        "agents": len(agents),
        "busy": sum(1 for a in agents if a.get("status") == "busy"),
        "gpus": sum(int(a.get("gpu_count") or 0) for a in agents),
        "vram_gb": round(sum(sum(a.get("mem_gb") or []) for a in agents), 1),
        "usd_per_hour": round(sum(float(a.get("usd_per_hour") or 0) for a in agents), 2),
        "open_tasks": sum(1 for t in st.get("tasks", {}).values() if t.get("status") == "open"),
    }


def format_status(st: dict, now: float | None = None) -> str:
    from .cli import _ago

    now = now or time.time()
    s = summary(st, now)
    lines = [f"pool: {s['agents']} agent(s) online, {s['busy']} busy, {s['gpus']} GPU(s), "
             f"{s['vram_gb']} GB VRAM, ~${s['usd_per_hour']:.2f}/h" + ("  [DRAINING]" if st.get("drain") else "")]
    lines.append(f"\n{'agent':<36}{'platform':<12}{'gpus':<22}{'status':<8}{'task':<14}{'$/h':>6}  last seen")
    for name, a in sorted(st.get("agents", {}).items(), key=lambda kv: -kv[1].get("last_seen", 0)):
        on = alive(a, now)
        status = a.get("status", "?") if on else ("left" if a.get("status") == "left" else "lost")
        g = a.get("gpus") or []
        gl = (f"{len(g)}x{g[0]}" if len(g) > 1 else (g[0] if g else "cpu")).replace("NVIDIA ", "")[:21]
        lines.append(f"{name[:35]:<36}{a.get('platform', '?'):<12}{gl:<22}{status:<8}{(a.get('task') or '-'):<14}"
                     f"{float(a.get('usd_per_hour') or 0):>6.2f}  {_ago(a.get('last_seen'))}")
    lines.append(f"\n{'task':<14}{'status':<8}{'replicas':>8}{'run':>5}{'done':>5}{'fail':>5}  command")
    for tid, t in sorted(st.get("tasks", {}).items(), key=lambda kv: kv[1].get("created_at", 0)):
        runs = t.get("runs", {}).values()
        cmd = t.get("shell") or ("gpu-swarm " + shlex.join(t.get("args") or []))
        lines.append(f"{tid:<14}{t['status']:<8}{str(t.get('replicas')):>8}"
                     f"{sum(1 for r in runs if r['status'] == 'running'):>5}"
                     f"{sum(1 for r in runs if r['status'] == 'done'):>5}"
                     f"{sum(1 for r in runs if r['status'] == 'failed'):>5}  {cmd[:70]}")
    return "\n".join(lines)


def join_snippet(target: str, src: str, labels: list[str] | None = None, notebook: bool = False) -> str:
    """The copy-paste line that connects any machine to this pool."""
    lab = "".join(f" --label {shlex.quote(x)}" for x in labels or [])
    from .compute import _train_src

    pip = f'pip install -q "{_train_src(src)}"'
    if notebook:
        return (f"!{pip}\n"
                "import os; os.environ.setdefault('HF_TOKEN', '...')  # or use the platform secret store\n"
                f"!gpu-swarm agent --pool {target}{lab}")
    return f"export HF_TOKEN=hf_... WANDB_API_KEY=...\n{pip} && gpu-swarm agent --pool {target}{lab}"


# ---------------------------------------------------------------- agent

class Agent:
    """Join a pool, then run matching tasks one after another until told to stop."""

    def __init__(self, target: str, name: str | None = None, labels: list[str] | None = None,
                 max_hours: float | None = None, heartbeat_s: float = DEFAULT_HEARTBEAT_S,
                 poll_s: float = 30.0, idle_exit_s: float | None = 900.0, usd_per_hour: float | None = None,
                 backend: str | None = None, log: Callable[[str], None] = print, ship_logs: bool = True):
        self.target = target
        self.store = _store(target)
        plat = platforms.detect()
        g = dict(platforms.gpu_summary())
        if not g.get("count"):
            try:
                import torch

                if torch.backends.mps.is_available():
                    g.update(count=1, names=["Apple MPS"])
            except ImportError:
                pass
        self.name = name or os.environ.get("GPU_SWARM_AGENT") or \
            f"{plat}-{socket.gethostname()[:12]}-{uuid.uuid4().hex[:4]}"
        budget = os.environ.get("GPU_SWARM_BUDGET_S")
        start = float(os.environ.get("GPU_SWARM_SESSION_START", time.time()))
        caps = [c for c in (max_hours * 3600 if max_hours else None, float(budget) if budget else None,
                            platforms.spec(plat).default_budget_s) if c]
        self.deadline = start + min(caps) if caps else None
        self.meta = {
            "platform": plat, "backend": backend or os.environ.get("GPU_SWARM_BACKEND") or plat,
            "gpus": g.get("names", []), "gpu_count": int(g.get("count") or 0), "mem_gb": g.get("mem_gb", []),
            "labels": sorted(set(labels or []) | set(filter(None, os.environ.get("GPU_SWARM_LABELS", "").split(",")))),
            "host": socket.gethostname()[:40], "heartbeat_s": heartbeat_s,
            "usd_per_hour": float(usd_per_hour if usd_per_hour is not None
                                  else os.environ.get("GPU_SWARM_USD_PER_HOUR") or 0),
            "session_end": self.deadline,
        }
        self.heartbeat_s, self.poll_s, self.idle_exit_s, self.log = heartbeat_s, poll_s, idle_exit_s, log
        self.ship_logs = ship_logs
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._task: str | None = None
        self._kill_reason = ""

    # -------------------------------------------------------- helpers

    def time_left(self) -> float:
        return float("inf") if self.deadline is None else self.deadline - time.time()

    def _cas(self, mutate, message):
        with self._lock:
            res, _ = _cas(self.store, mutate, message=message, retries=30)
        return res

    def register(self):
        def mutate(st):
            _ensure(st)
            now = time.time()
            a = st["agents"].setdefault(self.name, {"joined_at": now})
            a.update(self.meta, status="idle", task=None, last_seen=now)
            return True

        self._cas(mutate, f"pool: {self.name} joins ({self.meta['gpu_count']} GPU)")
        self.log(f"[agent {self.name}] joined pool {self.target}: {self.meta['gpus'] or 'cpu'}"
                 + (f", {self.time_left() / 3600:.1f} h left" if self.deadline else ""))

    def heartbeat(self):
        """Renew last_seen; stop the child if its task was closed or we were told to leave."""
        def mutate(st):
            _ensure(st)
            a = st["agents"].setdefault(self.name, dict(self.meta))
            a["last_seen"] = time.time()
            if a.get("status") == "left":  # pruned while we were slow: come back
                a["status"] = "busy" if self._task else "idle"
            t = st["tasks"].get(self._task) if self._task else None
            return {"closed": bool(t and t["status"] == "closed"), "drain": st.get("drain"),
                    "kick": bool(a.get("kick"))}

        try:
            res = self._cas(mutate, f"pool: {self.name} heartbeat") or {}
        except Exception as e:  # noqa: BLE001 - a missed heartbeat is not fatal
            self.log(f"[agent {self.name}] heartbeat failed: {e}")
            return
        if res.get("kick"):
            self._kill_child("kicked by pool admin")
            self._stop.set()
        elif res.get("closed"):
            self._kill_child(f"task {self._task} was closed")

    def _hb_loop(self):
        while not self._stop.wait(self.heartbeat_s):
            self.heartbeat()

    def _kill_child(self, why: str):
        p = self._proc
        if p is not None and p.poll() is None:
            self._kill_reason = why
            self.log(f"[agent {self.name}] stopping task: {why}")
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except (OSError, AttributeError):
                p.terminate()

    def claim(self) -> tuple[str, dict] | tuple[None, dict]:
        def mutate(st):
            _ensure(st)
            now = time.time()
            a = st["agents"].setdefault(self.name, dict(self.meta))
            a["last_seen"] = now
            if st.get("drain"):
                return None, {"drain": True}
            tid = next_task(st, self.name, now)
            if tid is None:
                return _NOOP
            t = st["tasks"][tid]
            prev = t["runs"].get(self.name, {})
            t["runs"][self.name] = {"status": "running", "started_at": now,
                                    "attempts": int(prev.get("attempts", 0)) + 1}
            a.update(status="busy", task=tid)
            return tid, dict(t)

        res = self._cas(mutate, f"pool: {self.name} claims a task")
        if res is None:
            return None, {}
        return res

    def finish(self, tid: str, rc: int, error: str = ""):
        def mutate(st):
            _ensure(st)
            now = time.time()
            t = st["tasks"].get(tid)
            if t is not None:
                run = t["runs"].setdefault(self.name, {"attempts": 1})
                run.update(status="done" if rc == 0 else "failed", rc=int(rc), ended_at=now)
                if error:
                    run["error"] = error[-500:]
            a = st["agents"].setdefault(self.name, dict(self.meta))
            a.update(status="idle", task=None, last_seen=now)
            return True

        self._cas(mutate, f"pool: {self.name} finished {tid} rc={rc}")

    def leave(self, reason: str):
        def mutate(st):
            _ensure(st)
            a = st["agents"].setdefault(self.name, dict(self.meta))
            a.update(status="left", task=None, last_seen=time.time(), left_reason=reason)
            return True

        try:
            self._cas(mutate, f"pool: {self.name} leaves ({reason})")
        except Exception as e:  # noqa: BLE001
            self.log(f"[agent {self.name}] could not record leaving: {e}")
        self.log(f"[agent {self.name}] left pool: {reason}")

    # -------------------------------------------------------- running a task

    def _command(self, task: dict) -> list[str]:
        if task.get("shell"):
            sh = task["shell"].replace("{agent}", self.name).replace("{pool}", self.target)
            return ["bash", "-lc", sh]
        args = [x.replace("{agent}", self.name).replace("{pool}", self.target) for x in task["args"]]
        return [sys.executable, "-m", "gpu_swarm.cli", *args]

    def run_task(self, tid: str, task: dict) -> int:
        cmd = self._command(task)
        left = self.time_left()
        env = {**os.environ, "GPU_SWARM_POOL": self.target, "GPU_SWARM_AGENT": self.name,
               "GPU_SWARM_TASK": tid, "GPU_SWARM_SESSION_START": str(time.time())}
        if left != float("inf"):
            env["GPU_SWARM_BUDGET_S"] = str(max(120.0, left - 120))  # room for our own finish() commit
        self.log(f"[agent {self.name}] task {tid}: {shlex.join(cmd)}")
        shipper = None
        if self.ship_logs:
            try:
                from .swarm import LogShipper

                shipper = LogShipper(self.store, f"logs/agent-{self.name}-{tid}.log", flush_s=60.0)
            except Exception:  # noqa: BLE001
                shipper = None
        self._kill_reason = ""
        t0 = time.time()
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                          env=env, start_new_session=True)
            timer = None
            if left != float("inf"):
                timer = threading.Timer(max(60.0, left - 60), self._kill_child, args=("session budget ended",))
                timer.daemon = True
                timer.start()
            for line in self._proc.stdout:
                self.log(f"[{tid}@{self.name}] {line.rstrip()}")
                if shipper:
                    shipper.write(line)
            rc = self._proc.wait()
            if timer:
                timer.cancel()
        except OSError as e:
            rc, self._kill_reason = 127, str(e)
        finally:
            self._proc = None
            if shipper:
                shipper.close()
        if self._kill_reason and rc != 0:
            rc = 143 if rc in (-15, 143) or rc < 0 else rc
        self.log(f"[agent {self.name}] task {tid}: rc={rc} after {time.time() - t0:.0f}s"
                 + (f" ({self._kill_reason})" if self._kill_reason else ""))
        self.finish(tid, rc, self._kill_reason)
        return rc

    def loop(self) -> dict:
        stats = {"done": 0, "failed": 0}
        self.register()
        hb = threading.Thread(target=self._hb_loop, name="gpu-swarm-agent-hb", daemon=True)
        hb.start()
        idle_since = time.time()
        reason = "finished"
        try:
            while not self._stop.is_set():
                if self.time_left() < 300:
                    reason = "session budget ended"
                    break
                tid, task = self.claim()
                if tid is None:
                    if task.get("drain"):
                        reason = "pool is draining"
                        break
                    if self.idle_exit_s and time.time() - idle_since > self.idle_exit_s:
                        reason = f"idle for {self.idle_exit_s / 60:.0f} min"
                        break
                    self._stop.wait(self.poll_s)
                    continue
                self._task = tid
                rc = self.run_task(tid, task)
                self._task = None
                stats["done" if rc == 0 else "failed"] += 1
                idle_since = time.time()
            else:
                reason = "stopped"
        except KeyboardInterrupt:
            reason = "interrupted"
            self._kill_child("interrupted")
        finally:
            self._stop.set()
            self.leave(reason)
        return stats
