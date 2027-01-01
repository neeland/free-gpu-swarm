"""Async DiLoCo across machines that can't talk to each other.

Each worker (a Kaggle, Colab, Lightning or Paperspace session) does:

    join   : pull the global weights theta_g (version v) into its model
    inner  : train locally with its own AdamW for H steps / T minutes
    sync   : pseudo-gradient  delta = theta_base - theta_local
             read the newest global (version v', maybe moved on by others)
             outer Nesterov step on it with delta, scaled by
                 weight = min(1, tokens / ref_tokens) / active_workers / (1 + staleness)^p
             commit new global + momentum with parent_commit = rev we read
             (lost the race? re-read and redo the merge)
    repeat until its session budget runs out, then a final sync and exit.

There is no coordinator: the Hugging Face Hub repo is the parameter server
and its commit history is the audit log. Workers can join and leave at any
time, run on different GPUs, and run at different speeds.

References: Douillard et al. 2023 "DiLoCo"; Jaghouar et al. 2024 "OpenDiLoCo";
Liu et al. 2024 "Asynchronous Local-SGD Training for Language Modeling".
"""

from __future__ import annotations

import os
import random
import socket
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import platforms
from .secrets import load_secrets
from .store import Conflict, Store, open_store

GLOBAL_WEIGHTS = "global/model.safetensors"
MOMENTUM = "outer/momentum.safetensors"
HISTORY_KEEP = 200


# ---------------------------------------------------------------- distributed

def _dist():
    try:
        import torch.distributed as d
    except ImportError:
        return None
    return d if d.is_available() and d.is_initialized() else None


def is_main() -> bool:
    d = _dist()
    return d is None or d.get_rank() == 0


def _broadcast(obj):
    d = _dist()
    if d is None:
        return obj
    box = [obj]
    d.broadcast_object_list(box, src=0)
    return box[0]


def _all_sum(x: float) -> float:
    d = _dist()
    if d is None:
        return x
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.tensor([float(x)], dtype=torch.float64, device=dev)
    d.all_reduce(t)
    return float(t.item())


def _broadcast_params(model):
    d = _dist()
    if d is None:
        return
    for p in model.parameters():
        d.broadcast(p.data, src=0)


# ---------------------------------------------------------------- tensors

def _snapshot(model) -> dict:
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}


def _load_into(model, theta: dict):
    import torch

    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(theta[n].to(device=p.device, dtype=p.dtype))


def _save(tensors: dict, path: str):
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in tensors.items()}, path)


def _load(path: str) -> dict:
    from safetensors.torch import load_file

    return load_file(path)


def outer_step(theta: dict, momentum: dict | None, delta: dict, weight: float,
               lr: float, mu: float, nesterov: bool = True) -> tuple[dict, dict]:
    """One outer SGD(+Nesterov) step: theta <- theta - lr * update(weight * delta)."""
    new_theta, new_m = {}, {}
    for k, d in delta.items():
        g = d * weight
        m = g.clone() if momentum is None else momentum[k] * mu + g
        upd = g + mu * m if nesterov else m
        new_theta[k] = theta[k] - lr * upd
        new_m[k] = m
    return new_theta, new_m


BUF_PREFIX = "buf::"  # Delayed Nesterov's pseudo-gradient buffer rides along in the momentum file


def delayed_nesterov_step(theta: dict, state: dict | None, delta: dict, weight: float, lr: float, mu: float,
                          every: int, count: int, c: float = 0.0) -> tuple[dict, dict, int, bool]:
    """Delayed Nesterov outer step (Liu et al. 2024, "Asynchronous Local-SGD", Algorithm 3).

    Applying Nesterov once per incoming pseudo-gradient amplifies the step when several workers
    report at about the same time (staleness ~ workers-1 on every merge), and can diverge.
    Instead, between momentum updates take a plain step on the (weighted) pseudo-gradient and add
    it to a buffer; every ``every`` merges fold the buffer into the momentum and take the Nesterov
    step. ``c`` in [0, 1/every] spreads some momentum over the in-between steps (0 = paper default).
    With ``every=1`` this is exactly classic Nesterov (:func:`outer_step`).

    ``state`` holds momentum under the parameter names and the buffer under ``buf::<name>``.
    Returns (new_theta, new_state, new_count, momentum_was_updated).
    """
    import torch

    state = state or {}
    new_theta, new_state = {}, {}
    count += 1
    boundary = count >= max(1, every)
    for k, d in delta.items():
        g = d * weight
        m = state.get(k)
        m = torch.zeros_like(g) if m is None else m
        buf = state.get(BUF_PREFIX + k)
        buf = g.clone() if buf is None else buf + g
        if boundary:
            m = mu * m + buf
            new_theta[k] = theta[k] - lr * ((1 - c * every + c) * mu * m + g)
            buf = torch.zeros_like(g)
        else:
            new_theta[k] = theta[k] - lr * (c * mu * m + g)
        new_state[k] = m
        new_state[BUF_PREFIX + k] = buf
    return new_theta, new_state, (0 if boundary else count), boundary


# ---------------------------------------------------------------- log shipping

class LogShipper:
    """Tee a worker's stdout/stderr into logs/<worker>.log in the shared repo.

    Commits are flush-on-a-timer and tolerate Hub contention. If an upload fails
    the full local log is retried at the next flush, so no lines are lost.
    """

    def __init__(self, store: Store, path: str, flush_s: float = 30.0):
        self.store = store
        self.path = path
        fd, name = tempfile.mkstemp(prefix="gpu-swarm-log-")
        os.close(fd)
        self.local = Path(name)
        self.flush_s = flush_s
        self._buf: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._uploaded = 0
        self._thread = threading.Thread(target=self._run, name="gpu-swarm-logship", daemon=True)
        self._thread.start()

    def write(self, data: str):
        if data:
            with self._lock:
                self._buf.append(data)

    def _run(self):
        while not self._stop.wait(self.flush_s):
            self.flush()

    def flush(self):
        with self._lock:
            chunk = "".join(self._buf)
            self._buf.clear()
        if chunk:
            with open(self.local, "a", encoding="utf-8") as f:
                f.write(chunk)
        size = self.local.stat().st_size if self.local.exists() else 0
        if size > self._uploaded:
            try:
                self.store.put_files({self.path: str(self.local)}, message=f"log: {self.path}")
                self._uploaded = size
            except Exception:  # noqa: BLE001 - keep working; retry full local log next flush
                pass

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        self.flush()


class _Tee:
    def __init__(self, original, shipper: LogShipper):
        self._original = original
        self._shipper = shipper

    def write(self, data):
        n = self._original.write(data)
        self._shipper.write(data)
        return n

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        return self._original.flush()

    def __getattr__(self, name):
        return getattr(self._original, name)


# ---------------------------------------------------------------- config

@dataclass
class SwarmConfig:
    target: str                              # "user/repo" on the Hub, or "file:///abs/dir"
    wandb_project: str | None = "gpu-swarm"  # None disables W&B
    wandb_entity: str | None = None
    sync_every_s: float | None = 30 * 60     # sync after this much wall time...
    sync_every_steps: int | None = None      # ...or after this many inner steps (whichever first)
    budget_s: float | None = None            # session length; default comes from the platform
    exit_margin_s: float = 10 * 60           # leave this long before the provider kills us
    outer_lr: float = 0.7
    outer_momentum: float = 0.9
    nesterov: bool = True
    # "delayed_nesterov" (default for new swarms): stable when workers report at similar times.
    # "nesterov": the classic per-merge step (what swarms created before 0.2 keep using).
    outer_algo: str = "delayed_nesterov"
    outer_every: int | None = None  # momentum update every N merges; None = number of active workers
    staleness_power: float = 0.5
    max_tokens: int | None = None            # whole swarm stops at this many global tokens
    worker_name: str | None = None
    check_every: int = 10                    # steps between (cheap, collective) clock checks
    max_retries: int = 30
    retry_sleep_s: float = 3.0               # mean back-off after losing a commit race
    shard_count: int | None = None           # planned total worker sessions (for disjoint data shards)
    log_to_repo: bool = True                 # stream stdout/stderr to logs/<worker>.log
    log_flush_s: float = 30.0
    clock: callable = field(default=time.time, repr=False)


@dataclass
class JoinInfo:
    version: int
    tokens: int
    created: bool
    done: bool
    shard: int = 0
    shard_count: int = 1


class Swarm:
    def __init__(self, config: SwarmConfig, hparams: dict | None = None):
        self.cfg = config
        self.hparams = hparams or {}
        self.platform = platforms.detect()
        self.gpu = platforms.gpu_label()
        self.name = config.worker_name or (f"{os.environ['GPU_SWARM_AGENT']}-{uuid.uuid4().hex[:4]}"
                                           if os.environ.get("GPU_SWARM_AGENT") else
                                           f"{self.platform}-{socket.gethostname()[:12]}-{uuid.uuid4().hex[:4]}")
        budget = config.budget_s if config.budget_s is not None else platforms.spec(self.platform).default_budget_s
        if os.environ.get("GPU_SWARM_BUDGET_S"):  # hard cap set by `gpu-swarm acquire`
            cap = float(os.environ["GPU_SWARM_BUDGET_S"])
            budget = cap if budget is None else min(budget, cap)
        start = float(os.environ.get("GPU_SWARM_SESSION_START", config.clock()))
        self.deadline = None if budget is None else start + budget - config.exit_margin_s
        self.store: Store | None = None
        self.run = None
        self.base: dict | None = None
        self.base_version = -1
        self.momentum: dict | None = None
        self.momentum_version = -1
        self.global_tokens = 0
        self._steps = 0
        self._steps_since_sync = 0
        self._tokens_since_sync = 0.0
        self._loss_sum = 0.0
        self._loss_n = 0
        self._last_sync = config.clock()
        self.stopped_reason: str | None = None
        self._shipper: LogShipper | None = None
        self._tee_orig: tuple | None = None
        self.join_info: JoinInfo | None = None

    # ------------------------------------------------------------ lifecycle

    def join(self, model, tokenizer=None) -> JoinInfo:
        """Load the global weights into model (or seed the swarm with model)."""
        info = None
        if is_main():
            load_secrets()
            self.store = open_store(self.cfg.target)
            info = self._join_main(model, tokenizer)
            self._init_wandb()
            if self.cfg.log_to_repo and self.store is not None:
                self._shipper = LogShipper(self.store, f"logs/{self.name}.log", self.cfg.log_flush_s)
                self._tee_orig = (sys.stdout, sys.stderr)
                sys.stdout = _Tee(sys.stdout, self._shipper)
                sys.stderr = _Tee(sys.stderr, self._shipper)
                shipper_line = (f"[gpu-swarm] worker={self.name} platform={self.platform} gpu={self.gpu} "
                                f"shard={info.shard}/{info.shard_count} version={info.version} "
                                f"tokens={info.tokens:,}")
                self._shipper.write(shipper_line + "\n")
                print(shipper_line, flush=True)
        info = _broadcast(info)
        self.join_info = info
        _broadcast_params(model)
        return info

    def tick(self, model, tokens: int, loss: float | None = None) -> bool:
        """Call once per optimizer step on every rank. Returns True when it's time to stop."""
        self._steps += 1
        self._steps_since_sync += 1
        self._tokens_since_sync += tokens
        if loss is not None:
            self._loss_sum += float(loss)
            self._loss_n += 1
        if self._steps % self.cfg.check_every:
            return False
        decision = None
        if is_main():
            now = self.cfg.clock()
            out_of_time = self.deadline is not None and now >= self.deadline
            due = (self.cfg.sync_every_s is not None and now - self._last_sync >= self.cfg.sync_every_s) or \
                  (self.cfg.sync_every_steps is not None and self._steps_since_sync >= self.cfg.sync_every_steps)
            decision = (due or out_of_time, out_of_time)
        sync, stop = _broadcast(decision)
        if sync:
            stop = self.sync(model) or stop
        if stop and not self.stopped_reason:
            self.stopped_reason = "session budget"
        return stop

    def sync(self, model) -> bool:
        """Merge local progress into the global model. Collective. Returns True if the swarm says stop."""
        tokens = _all_sum(self._tokens_since_sync)
        result = None
        if is_main():
            if self._steps_since_sync == 0:
                result = (False, False)
            else:
                result = self._merge_main(model, int(tokens))
        changed, stop = _broadcast(result)
        if changed:
            _broadcast_params(model)
        self._steps_since_sync = 0
        self._tokens_since_sync = 0.0
        self._loss_sum, self._loss_n = 0.0, 0
        self._last_sync = self.cfg.clock()
        if stop:
            self.stopped_reason = self.stopped_reason or "swarm stop/done"
        return stop

    def leave(self, model):
        """Final sync, then close the W&B run and the log shipper. Call on every rank."""
        if self._steps_since_sync:
            self.sync(model)
        if is_main():
            info = self.join_info
            if self.run is not None:
                summary = {
                    "stopped_reason": self.stopped_reason or "finished",
                    "swarm/global_tokens": self.global_tokens,
                    "swarm/version": self.base_version,
                    "swarm/local_steps": self._steps,
                    "swarm/shard": info.shard if info else None,
                    "swarm/shard_count": info.shard_count if info else None,
                }
                self.run.summary.update({k: v for k, v in summary.items() if v is not None})
                try:
                    self.run.log({"swarm/global_tokens": self.global_tokens, "swarm/version": self.base_version})
                except Exception:  # noqa: BLE001
                    pass
                self.run.finish()
            if self._shipper is not None:
                print(f"[gpu-swarm] worker={self.name} leaving: {self.stopped_reason or 'finished'} "
                      f"steps={self._steps} version={self.base_version} tokens={self.global_tokens:,}", flush=True)
                if self._tee_orig is not None:
                    sys.stdout, sys.stderr = self._tee_orig
                    self._tee_orig = None
                self._shipper.close()
                self._shipper = None

    def log(self, metrics: dict):
        if is_main() and self.run is not None:
            self.run.log({**metrics, "swarm/global_tokens": self.global_tokens + self._tokens_since_sync,
                          "swarm/version": self.base_version})

    # ------------------------------------------------------------ main-rank internals

    def _active_window(self) -> float:
        return max(2 * (self.cfg.sync_every_s or 3600), 600.0)

    def _desired_shards(self) -> int | None:
        if self.cfg.shard_count:
            return int(self.cfg.shard_count)
        env = os.environ.get("GPU_SWARM_SHARD_COUNT")
        try:
            return int(env) if env else None
        except ValueError:
            return None

    def _worker_entry(self, state: dict, now: float) -> dict:
        workers = state.setdefault("workers", {})
        w = workers.get(self.name)
        if w is None:
            window = self._active_window()
            used = {int(o["shard"]) for n, o in workers.items()
                    if n != self.name and o.get("shard") is not None
                    and now - o.get("last_seen", 0) <= window}
            slot = 0
            while slot in used:
                slot += 1
            w = workers[self.name] = {
                "platform": self.platform, "gpu": self.gpu, "gpu_count": platforms.gpu_summary()["count"] or 1,
                "first_seen": now, "merges": 0, "tokens": 0, "shard": slot, "status": "running",
            }
        elif "shard" not in w:
            w["shard"] = 0
            w.setdefault("gpu_count", platforms.gpu_summary()["count"] or 1)
        w["last_seen"] = now
        desired = self._desired_shards()
        cur = int(state.get("shard_count") or 0)
        state["shard_count"] = max(cur, desired or 0, int(w["shard"]) + 1)
        return w

    def _active_workers(self, state: dict, now: float) -> int:
        window = self._active_window()
        return max(1, sum(1 for w in state.get("workers", {}).values() if now - w.get("last_seen", 0) <= window))

    def _join_main(self, model, tokenizer) -> JoinInfo:
        for _ in range(self.cfg.max_retries):
            snap = self.store.read()
            now = self.cfg.clock()
            try:
                if not snap.state:
                    return self._create(model, tokenizer, snap.rev, now)
                st = snap.state
                theta = _load(self.store.download([GLOBAL_WEIGHTS], snap.rev)[GLOBAL_WEIGHTS])
                _load_into(model, theta)
                self.base, self.base_version = theta, st["version"]
                self.global_tokens = st["tokens"]
                w = self._worker_entry(st, now)
                self.store.commit(st, snap.rev, message=f"join {self.name} ({self.platform}, {self.gpu})")
                return JoinInfo(st["version"], st["tokens"], False, bool(st.get("done") or st.get("stop")),
                                int(w.get("shard", 0)), int(st.get("shard_count", 1)))
            except Conflict:
                time.sleep(random.uniform(0.2, 1) * self.cfg.retry_sleep_s)
        raise RuntimeError("could not join swarm: too many concurrent commits")

    def _create(self, model, tokenizer, rev, now) -> JoinInfo:
        theta = _snapshot(model)
        tmp = Path(tempfile.mkdtemp(prefix="gpu-swarm-init-"))
        files = {}
        _save(theta, str(tmp / "model.safetensors"))
        files[GLOBAL_WEIGHTS] = str(tmp / "model.safetensors")
        # Make global/ loadable with from_pretrained(repo, subfolder="global").
        export = tmp / "export"
        if hasattr(getattr(model, "config", None), "save_pretrained"):
            model.config.save_pretrained(export)
        if getattr(model, "generation_config", None) is not None:
            try:
                model.generation_config.save_pretrained(export)
            except Exception:  # noqa: BLE001 - models without a generation config
                pass
        if tokenizer is not None:
            tokenizer.save_pretrained(export)
        if export.exists():
            for p in export.rglob("*"):
                if p.is_file():
                    files[f"global/{p.relative_to(export)}"] = str(p)
        st = {
            "version": 0, "tokens": 0, "merges": 0, "ref_tokens": None,
            "outer": {"lr": self.cfg.outer_lr, "momentum": self.cfg.outer_momentum,
                      "nesterov": self.cfg.nesterov, "staleness_power": self.cfg.staleness_power,
                      "algo": self.cfg.outer_algo if self.cfg.nesterov else "nesterov",
                      "every": self.cfg.outer_every, "count": 0},
            "max_tokens": self.cfg.max_tokens, "stop": False, "done": False,
            "hparams": self.hparams, "created_at": now, "workers": {}, "history": [], "shard_count": 1,
            "job_id": os.environ.get("GPU_SWARM_JOB_ID"),
        }
        w = self._worker_entry(st, now)
        self.store.commit(st, rev, files=files, message=f"create swarm from {self.name}")
        self.base, self.base_version = theta, 0
        return JoinInfo(0, 0, True, False, int(w.get("shard", 0)), int(st.get("shard_count", 1)))

    def _merge_main(self, model, tokens: int) -> tuple[bool, bool]:
        local = _snapshot(model)
        delta = {k: self.base[k] - local[k] for k in local}
        avg_loss = self._loss_sum / self._loss_n if self._loss_n else None
        for attempt in range(self.cfg.max_retries):
            snap = self.store.read()
            st, now = snap.state, self.cfg.clock()
            try:
                head_v = st["version"]
                need = []
                if head_v != self.base_version:
                    need.append(GLOBAL_WEIGHTS)
                if st["merges"] > 0 and self.momentum_version != head_v:
                    need.append(MOMENTUM)
                got = self.store.download(need, snap.rev) if need else {}
                theta = _load(got[GLOBAL_WEIGHTS]) if GLOBAL_WEIGHTS in got else self.base
                mom = _load(got[MOMENTUM]) if MOMENTUM in got else (self.momentum if st["merges"] else None)

                o = st["outer"]
                staleness = head_v - self.base_version
                ref = st.get("ref_tokens") or tokens
                active = self._active_workers(st, now)
                weight = min(1.0, tokens / ref) / active / (1 + staleness) ** o["staleness_power"]
                if o.get("algo") == "delayed_nesterov":
                    every = int(o.get("every") or active)
                    new_theta, new_mom, o["count"], _ = delayed_nesterov_step(
                        theta, mom, delta, weight, o["lr"], o["momentum"], every, int(o.get("count", 0)))
                else:  # swarms created before 0.2, or nesterov=False
                    new_theta, new_mom = outer_step(theta, {k: v for k, v in (mom or {}).items()
                                                            if not k.startswith(BUF_PREFIX)} or None,
                                                    delta, weight, o["lr"], o["momentum"], o["nesterov"])

                tmp = Path(tempfile.mkdtemp(prefix="gpu-swarm-merge-"))
                _save(new_theta, str(tmp / "w.safetensors"))
                _save(new_mom, str(tmp / "m.safetensors"))

                st["version"] = head_v + 1
                st["merges"] += 1
                st["tokens"] += tokens
                st["ref_tokens"] = ref
                w = self._worker_entry(st, now)
                w["merges"] += 1
                w["tokens"] += tokens
                st["history"] = (st.get("history", []) + [{
                    "version": st["version"], "worker": self.name, "platform": self.platform, "gpu": self.gpu,
                    "staleness": staleness, "weight": round(weight, 4), "tokens": tokens,
                    "loss": avg_loss, "t": now,
                }])[-HISTORY_KEEP:]
                if st.get("max_tokens") and st["tokens"] >= st["max_tokens"]:
                    st["done"] = True
                self.store.commit(st, snap.rev, files={GLOBAL_WEIGHTS: str(tmp / "w.safetensors"),
                                                       MOMENTUM: str(tmp / "m.safetensors")},
                                  message=f"v{st['version']}: {self.name} +{tokens} tok, stale={staleness}")
            except Conflict:
                time.sleep(random.uniform(0.3, 1.7) * self.cfg.retry_sleep_s * (1 + attempt / 5))
                continue
            _load_into(model, new_theta)
            self.base, self.base_version = new_theta, st["version"]
            self.momentum, self.momentum_version = new_mom, st["version"]
            self.global_tokens = st["tokens"]
            if self.run is not None:
                self.run.log({"swarm/global_tokens": st["tokens"], "swarm/version": st["version"],
                              "swarm/staleness": staleness, "swarm/merge_weight": weight,
                              "swarm/active_workers": active, "swarm/merge_retries": attempt})
            return True, bool(st.get("stop") or st.get("done"))
        raise RuntimeError("merge failed: too many concurrent commits")

    def _init_wandb(self):
        if not self.cfg.wandb_project:
            return
        import wandb

        group = self.cfg.target.rsplit("/", 1)[-1]
        self.run = wandb.init(
            project=self.cfg.wandb_project, entity=self.cfg.wandb_entity, group=group,
            name=self.name, job_type=self.platform, tags=[self.platform, self.gpu],
            config={**self.hparams, "swarm/target": self.cfg.target, "swarm/platform": self.platform,
                    "swarm/gpu": self.gpu, "swarm/outer_lr": self.cfg.outer_lr},
        )
        # Every worker's charts share one x-axis: tokens the whole swarm has seen.
        self.run.define_metric("swarm/global_tokens")
        self.run.define_metric("*", step_metric="swarm/global_tokens")
