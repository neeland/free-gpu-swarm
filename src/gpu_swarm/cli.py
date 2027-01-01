"""gpu-swarm command line: doctor, status, stop/resume, launch, kaggle, lightning."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time

from . import platforms
from .secrets import load_secrets
from .store import open_store

DEFAULT_SRC = os.environ.get("GPU_SWARM_SRC", "git+https://github.com/neeland/free-gpu-swarm")


def allow_paid_default() -> bool:
    """Free compute only, unless --allow-paid or GPU_SWARM_ALLOW_PAID=1."""
    return os.environ.get("GPU_SWARM_ALLOW_PAID", "").lower() in ("1", "true", "yes")


def _ago(t: float | None) -> str:
    if not t:
        return "-"
    s = time.time() - t
    for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
        if s >= n:
            return f"{s / n:.1f}{unit} ago"
    return f"{s:.0f}s ago"


def cmd_doctor(a):
    p = platforms.detect()
    print(f"platform : {p}")
    print(f"gpu      : {platforms.gpu_summary()}")
    found = load_secrets()
    for k, ok in found.items():
        print(f"{k:<14}: {'ok' if ok else 'MISSING  -> ' + platforms.spec(p).secrets_hint}")
    if found.get("HF_TOKEN"):
        try:
            from huggingface_hub import whoami

            print(f"hf user  : {whoami()['name']}")
        except Exception as e:  # noqa: BLE001
            print(f"hf user  : FAILED ({e.__class__.__name__}) - token invalid or no internet")
    try:
        import accelerate  # noqa: F401
        import torch  # noqa: F401

        print("train extras: ok")
    except ImportError:
        print("train extras: missing -> pip install 'free-gpu-swarm[train]'")
    return 0 if all(found.values()) else 1


def cmd_status(a):
    load_secrets()
    snap = open_store(a.target).read()
    st = snap.state
    if not st:
        print("no swarm here yet")
        return 1
    if a.json:
        print(json.dumps(st, indent=2))
        return 0
    flag = "DONE" if st.get("done") else ("STOP REQUESTED" if st.get("stop") else "running")
    goal = f" / {st['max_tokens']:,}" if st.get("max_tokens") else ""
    print(f"{a.target}  [{flag}]  version {st['version']}  tokens {st['tokens']:,}{goal}  merges {st['merges']}")
    print(f"outer: {st['outer']}")
    print(f"\n{'worker':<34}{'platform':<12}{'gpu':<14}{'shard':>5}{'merges':>7}{'tokens':>14}  last seen")
    for name, w in sorted(st.get("workers", {}).items(), key=lambda kv: -kv[1].get("last_seen", 0)):
        print(f"{name:<34}{w.get('platform',''):<12}{w.get('gpu',''):<14}{str(w.get('shard','-')):>5}"
              f"{w['merges']:>7}{w['tokens']:>14,}  {_ago(w.get('last_seen'))}")
    print("\nrecent merges:")
    for h in st.get("history", [])[-a.last:]:
        loss = f"{h['loss']:.4f}" if h.get("loss") is not None else "-"
        print(f"  v{h['version']:<6} {h['worker']:<34} stale={h['staleness']:<3} w={h['weight']:<7} "
              f"tok={h['tokens']:<12,} loss={loss}  {_ago(h['t'])}")
    try:
        from . import fleet as _fleet

        fst = open_store(a.target, state_file=_fleet.FLEET_FILE).read().state
        if fst:
            print(f"\nfleet {fst.get('job_id')} [{fst.get('status')}]: "
                  + ", ".join(f"{sid}={s.get('status')}(rc={s.get('rc')})" for sid, s in fst.get("slots", {}).items()))
    except Exception:  # noqa: BLE001
        pass
    return 0


def _set_flag(a, key, value):
    load_secrets()
    store = open_store(a.target)
    for _ in range(10):
        snap = store.read()
        if not snap.state:
            print("no swarm here yet")
            return 1
        snap.state[key] = value
        try:
            store.commit(snap.state, snap.rev, message=f"cli: {key}={value}")
            print(f"{key} = {value}  (workers notice at their next sync)")
            return 0
        except Exception:  # noqa: BLE001 - Conflict: retry
            time.sleep(2)
    return 1


def cmd_stop(a):
    return _set_flag(a, "stop", True)


def cmd_resume(a):
    return _set_flag(a, "stop", False)


def launch_command(script: str, args: list[str], module: bool = False) -> list[str]:
    n = max(1, platforms.gpu_summary()["count"])
    target = ["-m", script] if module else [script]
    if n == 1:
        return [sys.executable, *target, *args]
    return [sys.executable, "-m", "accelerate.commands.launch", "--multi_gpu", f"--num_processes={n}",
            *target, *args]


def cmd_launch(a):
    """Run a training script on every local GPU (accelerate DDP when >1)."""
    load_secrets()
    os.environ.setdefault("GPU_SWARM_SESSION_START", str(time.time()))
    cmd = launch_command(a.script, a.args, a.module)
    print("+", shlex.join(cmd), flush=True)
    return subprocess.call(cmd)


def cmd_kaggle(a):
    from .launchers.kaggle import push

    return push(a)


def cmd_lightning(a):
    from .compute import Lightning

    args = ["launch", "-m", "gpu_swarm.examples.tiny_lm", *a.args]
    return Lightning(a.teamspace).acquire(args, a.max_hours, [a.machine], print, a.src)


def _backends(s):
    return [b.strip() for b in s.split(",") if b.strip()]


def _kv_ints(specs):
    out = {}
    for spec_ in specs or []:
        k, _, v = spec_.partition("=")
        if k and v:
            out[k.strip()] = int(v)
    return out


def _acc_map(specs):
    out = {}
    for spec_ in specs or []:
        backend, _, lst = spec_.partition("=")
        out[backend] = [x for x in lst.split(",") if x]
    return out


def _plan_from_args(a):
    from .compute import avail, plan

    names = _backends(a.on or (getattr(a, "backends", None) or "")) or None
    statuses = None
    if getattr(a, "probe", False):
        statuses = {s.backend: s for s in avail(names, probe=True)}
    return plan(
        backends=names, max_hours=a.max_hours, allow_paid=a.allow_paid, budget_usd=a.budget_usd,
        accelerators_map=_acc_map(a.gpus), slots=_kv_ints(a.slots), max_gpus=a.max_gpus,
        include_local=not a.no_local, statuses=statuses,
    )


def cmd_plan(a):
    from .compute import format_plan

    load_secrets()
    p = _plan_from_args(a)
    if a.json:
        from dataclasses import asdict
        print(json.dumps({"allocations": [asdict(x) for x in p.allocations], "skipped": p.skipped,
                          "total_gpus": p.total_gpus, "est_usd": p.est_usd,
                          "est_credits": p.est_credits}, indent=2, default=str))
        return 0
    print(format_plan(p))
    return 0


def _fleet_signal(signum, frame):
    from . import compute

    compute.CANCEL.set()
    print(f"\n[gpu-swarm] received signal {signum}; cancelling fleet (cleanup in progress)...", flush=True)


def cmd_fleet(a):
    from . import compute, fleet
    from .compute import format_plan

    load_secrets()
    if a.fleet_cmd == "status":
        st = open_store(a.target, state_file=fleet.FLEET_FILE).read().state
        if a.json:
            print(json.dumps(st, indent=2))
        else:
            print(fleet.format_status(st))
        return 0
    if a.fleet_cmd != "up":
        return 2
    args = list(a.args or [])
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        print("give the gpu-swarm command to run across the fleet after --, e.g.\n"
              "  gpu-swarm fleet up you/my-swarm --on kaggle,colab,local --max-hours 1 -- "
              "launch -m gpu_swarm.examples.tiny_lm")
        return 2
    compute.CANCEL.clear()
    old_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old_handlers[sig] = signal.signal(sig, _fleet_signal)
        except Exception:  # noqa: BLE001 - e.g. non-main thread
            pass
    try:
        p = _plan_from_args(a)
        print(format_plan(p))
        if not p.allocations:
            print("no GPUs allocated; run gpu-swarm avail to see why")
            return 1
        return fleet.up(a.target, args, p, src=a.src, dry_run=a.dry_run)
    except KeyboardInterrupt:
        compute.CANCEL.set()
        return 130
    finally:
        for sig, h in old_handlers.items():
            try:
                signal.signal(sig, h)
            except Exception:  # noqa: BLE001
                pass


def cmd_audit(a):
    from .audit import build_audit, format_audit

    load_secrets()
    r = build_audit(a.target, deep=a.deep, tail=a.tail)
    if a.json:
        print(json.dumps(r, indent=2, default=str))
    else:
        print(format_audit(r))
    return 0 if r.get("ok") else 1


def cmd_avail(a):
    from .compute import avail, status_dicts

    sts = avail(_backends(a.backends) if a.backends else None, probe=a.probe)
    if a.json:
        print(json.dumps(status_dicts(sts), indent=2))
        return 0
    for s in sts:
        mark = "READY" if s.ready else "  -  "
        print(f"{mark} {s.backend:<11} signed_in={'yes' if s.signed_in else 'NO ':<4} can_start={s.can_start:<8} "
              f"quota: {s.quota}")
        if s.note or s.gpus:
            print(f"{'':6}{s.note}{'  gpus: ' + ', '.join(s.gpus) if s.gpus else ''}")
    if not a.probe:
        print("\n(can_start=unknown means nothing has been tried yet. --probe starts and stops a GPU, "
              "which may cost a minute of credits.)")
    return 0


def cmd_acquire(a):
    from .compute import BACKENDS, Lightning, acquire, avail

    if not a.args:
        print("give the gpu-swarm command to run on each GPU after --, e.g.\n"
              "  gpu-swarm acquire --on kaggle,colab -- map work you/my-job\n"
              "  gpu-swarm acquire --on kaggle,colab -- launch -m gpu_swarm.examples.tiny_lm --target you/repo")
        return 2
    load_secrets()
    sts = {s.backend: s for s in avail()}
    names = _backends(a.on) if a.on else [
        n for n, s in sts.items()
        if s.ready and BACKENDS[n].automated and n != "local" and (not BACKENDS[n].paid or a.allow_paid)
        and s.can_start != "no"
    ]
    accs = _acc_map(a.gpus)
    if not a.allow_paid:
        from .compute import free_only

        names, accs, dropped = free_only(names, accs)
        for d in dropped:
            print(f"free mode: {d} (pass --allow-paid to include)")
    if not names:
        print("no automated backend is ready; run gpu-swarm avail --probe")
        return 1
    if a.sync_lightning_secrets and "lightning" in names:
        Lightning().sync_secrets(print)
    slots = {n: BACKENDS[n].default_slots(sts.get(n)) for n in names}
    slots.update(_kv_ints(a.slots))
    print(f"acquiring on {names} for at most {a.max_hours} h each: gpu-swarm {shlex.join(a.args)}")
    res = acquire(a.args, names, a.max_hours, accs, a.src, a.dry_run, slots=slots)
    print("results:", res)
    return 0 if any(rc == 0 for rc in res.values()) else 1


def cmd_map(a):
    from . import jobs

    load_secrets()
    if a.map_cmd == "create":
        items = None
        if a.items:
            with open(a.items, encoding="utf-8") as f:
                items = [json.loads(line) for line in f if line.strip()]
        r = jobs.create(a.target, a.run, inputs=a.inputs, items=items, setup=a.setup, lease_s=a.lease_minutes * 60,
                        max_attempts=a.max_attempts,
                        item_timeout_s=int(a.item_timeout_minutes * 60) if a.item_timeout_minutes else None)
        print(f"{r['added']} new items ({r['total']} given) at {r['url']}")
        print(f"start workers:  gpu-swarm acquire -- map work {a.target}     (or run `gpu-swarm map work {a.target}` anywhere)")
        return 0
    if a.map_cmd == "work":
        w = jobs.Worker(a.target, max_hours=a.max_hours or (float(os.environ["GPU_SWARM_BUDGET_S"]) / 3600
                                                           if os.environ.get("GPU_SWARM_BUDGET_S") else None),
                        wait=a.wait, batch=a.batch)
        print(f"worker {w.name} on {a.target}")
        print("worker stats:", w.loop())
        return 0
    if a.map_cmd == "status":
        st = open_store(a.target, state_file=jobs.QUEUE_FILE).read().state
        if not st:
            print("no job here")
            return 1
        if a.json:
            print(json.dumps(st, indent=2))
            return 0
        c = jobs.summary(st)
        total = sum(c.values())
        print(f"{a.target}: {c['done']}/{total} done  {c['running']} running  {c['pending']} pending  "
              f"{c['expired']} expired-lease  {c['failed']} failed{'  [STOP]' if st.get('stop') else ''}")
        print(f"cmd: {st['cmd']}")
        for name, w in sorted(st.get("workers", {}).items(), key=lambda kv: -kv[1].get("last_seen", 0)):
            print(f"  {name:<34}{w['platform']:<11}{w['gpu']:<12} done={w['done']:<5} failed={w['failed']:<4} "
                  f"{_ago(w.get('last_seen'))}")
        for iid, it in st["items"].items():
            if it["status"] == "failed" or (a.verbose and it["status"] != "done"):
                print(f"  {it['status']:<8} {iid}: {(it.get('error') or '').strip().splitlines()[-1:] }")
        return 0
    if a.map_cmd == "requeue":
        print(f"requeued {jobs.requeue(a.target)} items")
        return 0
    if a.map_cmd == "fetch":
        print("outputs in", jobs.fetch(a.target, a.out))
        return 0
    if a.map_cmd in ("stop", "resume"):
        store = open_store(a.target, state_file=jobs.QUEUE_FILE)
        jobs._cas(store, lambda st: st.__setitem__("stop", a.map_cmd == "stop") or True, message=f"map: {a.map_cmd}")
        print(f"stop = {a.map_cmd == 'stop'}")
        return 0
    return 2


def cmd_setup(a):
    from .onboard import wizard

    return wizard(a.providers or None, paid=a.paid, only_check=a.check)


def cmd_catalog(a):
    from .catalog import as_dicts, format_catalog, sources

    rows = sources(a.kind, a.route)
    print(json.dumps(as_dicts(rows), indent=2) if a.json else format_catalog(rows))
    return 0


def cmd_agent(a):
    from .pool import Agent

    load_secrets()
    ag = Agent(a.pool, name=a.name, labels=a.label, max_hours=a.max_hours, heartbeat_s=a.heartbeat,
               poll_s=a.poll, idle_exit_s=(a.idle_minutes * 60) if a.idle_minutes else None,
               usd_per_hour=a.usd_per_hour)
    stats = ag.loop()
    print(f"[agent {ag.name}] {stats}")
    return 0 if stats["failed"] == 0 else 1


def _require(a) -> dict:
    r = {}
    for k in ("min_gpus", "min_mem_gb", "max_usd_per_hour"):
        if getattr(a, k, None) is not None:
            r[k] = getattr(a, k)
    if a.platform:
        r["platforms"] = _backends(a.platform)
    if a.require_label:
        r["labels"] = a.require_label
    if a.gpu_name:
        r["gpu_names"] = _backends(a.gpu_name)
    if a.cpu_ok:
        r["cpu_ok"] = True
    return r


def cmd_pool(a):
    from . import compute, fleet, pool
    from .compute import format_plan

    load_secrets()
    c = a.pool_cmd
    if c == "create":
        print(f"pool ready: {pool.create(a.pool)}\nconnect any machine with:\n\n"
              + pool.join_snippet(a.pool, a.src))
        return 0
    if c == "join":
        print(pool.join_snippet(a.pool, a.src, a.label, notebook=a.notebook))
        return 0
    if c == "submit":
        args = list(a.args or [])
        if args[:1] == ["--"]:
            args = args[1:]
        if not args and not a.shell:
            print("give a gpu-swarm command after -- (or --shell 'cmd'), e.g.\n"
                  "  gpu-swarm pool submit you/pool -- launch -m gpu_swarm.examples.tiny_lm --target you/run")
            return 2
        reps = a.replicas if a.replicas == "all" else int(a.replicas)
        tid = pool.submit(a.pool, args=args or None, shell=a.shell, replicas=reps, require=_require(a),
                          name=a.name, max_attempts=a.max_attempts, priority=a.priority)
        print(f"task {tid} submitted (replicas={reps}); agents pick it up at their next poll")
        return 0
    if c == "status":
        st = pool.read(a.pool)
        print(json.dumps(st, indent=2) if a.json else pool.format_status(st))
        return 0
    if c == "close":
        print("closed" if pool.close(a.pool, a.task) else "no such open task")
        return 0
    if c in ("drain", "resume"):
        pool.set_drain(a.pool, c == "drain")
        print("agents finish their current task and exit" if c == "drain" else "pool accepting work again")
        return 0
    if c == "prune":
        print(f"marked {pool.prune(a.pool)} silent agent(s) as gone")
        return 0
    if c == "up":
        agent_args = ["agent", "--pool", a.pool, "--idle-minutes", str(a.idle_minutes)]
        for lab in a.label or []:
            agent_args += ["--label", lab]
        compute.CANCEL.clear()
        old = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                old[sig] = signal.signal(sig, _fleet_signal)
            except Exception:  # noqa: BLE001
                pass
        try:
            p = _plan_from_args(a)
            print(format_plan(p))
            if not p.allocations:
                print("no GPUs allocated; run gpu-swarm avail to see why")
                return 1
            pool.create(a.pool)
            return fleet.up(a.pool, agent_args, p, src=a.src, dry_run=a.dry_run)
        finally:
            if compute.CANCEL.is_set():
                try:
                    pool.set_drain(a.pool, True)
                except Exception:  # noqa: BLE001
                    pass
            for sig, h in old.items():
                try:
                    signal.signal(sig, h)
                except Exception:  # noqa: BLE001
                    pass
    return 2


_VALUE_FLAGS = {"--max-hours", "--budget-usd", "--max-gpus", "--src", "--on", "--backends", "--gpus", "--slots",
                "--replicas", "--name", "--shell", "--min-gpus", "--min-mem-gb", "--gpu-name", "--platform",
                "--require-label", "--max-usd-per-hour", "--max-attempts", "--priority"}


def _preprocess_fleet_up(argv):
    """Allow `fleet up TARGET --opts ... -- cmd` (options after the positional target)."""
    i = next((k for k in range(len(argv) - 1) if argv[k] in ("fleet", "pool")
              and argv[k + 1] == ("up" if argv[k] == "fleet" else "submit")), None)
    if i is None:
        return argv
    head, rest = argv[: i + 2], argv[i + 2:]
    if "--" in rest:
        j = rest.index("--")
        before, after = rest[:j], rest[j:]
    else:
        before, after = rest, []
    opts, target = [], None
    k = 0
    while k < len(before):
        tok = before[k]
        if tok in _VALUE_FLAGS:
            opts.append(tok)
            if k + 1 < len(before):
                opts.append(before[k + 1])
                k += 2
            else:
                k += 1
        elif tok.startswith("-"):
            opts.append(tok)
            k += 1
        else:
            if target is None:
                target = tok
            else:
                opts.append(tok)
            k += 1
    return head + opts + ([target] if target is not None else []) + after


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    argv = _preprocess_fleet_up(list(argv))
    ap = argparse.ArgumentParser(prog="gpu-swarm", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check platform, GPU, secrets, HF login").set_defaults(fn=cmd_doctor)

    s = sub.add_parser("status", help="show swarm state: workers, tokens, recent merges")
    s.add_argument("target", help="HF repo id (user/name) or file:///dir")
    s.add_argument("--last", type=int, default=10)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_status)

    for name, fn, h in (("stop", cmd_stop, "ask every worker to finish at its next sync"),
                        ("resume", cmd_resume, "clear the stop flag")):
        s = sub.add_parser(name, help=h)
        s.add_argument("target")
        s.set_defaults(fn=fn)

    s = sub.add_parser("launch", help="run a script on all local GPUs (accelerate if >1)")
    s.add_argument("-m", "--module", action="store_true", help="script is a python module path")
    s.add_argument("script")
    s.add_argument("args", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_launch)

    s = sub.add_parser("kaggle", help="push a GPU worker as a Kaggle script kernel (runs headless)")
    s.add_argument("--slug", required=True, help="kernel slug, e.g. myuser/swarm-worker")
    s.add_argument("--src", default=DEFAULT_SRC, help="pip spec to install gpu-swarm from")
    s.add_argument("--script", help="local training script to embed (default: built-in tiny_lm example)")
    s.add_argument("--accelerator", default="NvidiaTeslaT4", help="Kaggle accelerator (NvidiaTeslaT4 = GPU T4 x2)")
    s.add_argument("--max-hours", type=float, default=12, help="kernel run-time limit")
    s.add_argument("--dry-run", action="store_true", help="write the kernel folder but don't push")
    s.add_argument("args", nargs=argparse.REMAINDER, help="-- args for the training script")
    s.set_defaults(fn=cmd_kaggle)

    s = sub.add_parser("lightning", help="start a Lightning Studio on a GPU and run a worker in it")
    s.add_argument("--teamspace", default="general")
    s.add_argument("--machine", default="T4", help="lightning_sdk Machine name: T4, L4, A10G ...")
    s.add_argument("--max-hours", type=float, default=3, help="hard runtime cap; the studio is always stopped")
    s.add_argument("--src", default=DEFAULT_SRC)
    s.add_argument("args", nargs=argparse.REMAINDER, help="-- args for the built-in tiny_lm example")
    s.set_defaults(fn=cmd_lightning)

    s = sub.add_parser("avail", help="per backend: signed in? quota/balance? can it start a GPU now?")
    s.add_argument("--backends", help="comma list (default: all): ssh,kaggle,colab,lightning,local,vast,runpod,"
                   "modal,skypilot,hf_jobs,hf_zerogpu,paperspace")
    s.add_argument("--probe", action="store_true", help="actually start+stop the cheapest GPU to prove it (may cost credits)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_avail)

    s = sub.add_parser("acquire", help="get GPUs on several backends at once and run a gpu-swarm command on each")
    s.add_argument("--on", help="comma list of backends (default: every automated backend that's ready)")
    s.add_argument("--max-hours", type=float, default=2.0, help="hard cap per backend; machines are always stopped")
    s.add_argument("--gpus", action="append", metavar="BACKEND=GPU1,GPU2",
                   help="fallback order, e.g. colab=A100,L4,T4  lightning=L4,T4  kaggle=NvidiaTeslaT4")
    s.add_argument("--slots", action="append", metavar="BACKEND=N", help="concurrent sessions per backend (default 2 for kaggle, 1 otherwise)")
    s.add_argument("--allow-paid", "--paid", dest="allow_paid", action="store_true", default=allow_paid_default(),
                   help="also use paid backends/GPUs (default: free compute only; or GPU_SWARM_ALLOW_PAID=1)")
    s.add_argument("--budget-usd", type=float, default=None, help="max estimated paid spend (USD)")
    s.add_argument("--src", default=DEFAULT_SRC, help="pip spec the remote machines install gpu-swarm from")
    s.add_argument("--sync-lightning-secrets", action="store_true",
                   help="copy local HF_TOKEN/WANDB_API_KEY into Lightning teamspace secrets")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("args", nargs=argparse.REMAINDER, help="-- gpu-swarm command to run remotely")
    s.set_defaults(fn=cmd_acquire)

    # plan and fleet share the same allocation flags.
    def add_plan_flags(s):
        s.add_argument("--on", "--backends", dest="on", help="comma list of backends (default: all)")
        s.add_argument("--max-hours", type=float, default=2.0, help="planned session length per slot")
        s.add_argument("--allow-paid", "--paid", dest="allow_paid", action="store_true", default=allow_paid_default(),
                       help="also use paid backends/GPUs within --budget-usd (default: free only)")
        s.add_argument("--budget-usd", type=float, default=None, help="max estimated paid spend (USD)")
        s.add_argument("--gpus", action="append", metavar="BACKEND=GPU1,GPU2", help="accelerator order / flavors")
        s.add_argument("--slots", action="append", metavar="BACKEND=N", help="concurrent sessions per backend")
        s.add_argument("--max-gpus", type=int, default=None, help="cap total allocated GPUs")
        s.add_argument("--no-local", action="store_true", help="do not plan the local GPU")
        s.add_argument("--probe", action="store_true", help="probe backends first (may start/stop a GPU)")

    s = sub.add_parser("plan", help="show the best GPU allocation across backends within budgets")
    add_plan_flags(s)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_plan)

    f = sub.add_parser("fleet", help="run one job across every allocated GPU; logs, sync, audit")
    fsub = f.add_subparsers(dest="fleet_cmd", required=True)
    s = fsub.add_parser("up", help="allocate GPUs and run one gpu-swarm command on all of them together")
    s.add_argument("target", help="HF repo id (user/name) or file:///dir for swarm + fleet state")
    add_plan_flags(s)
    s.add_argument("--src", default=DEFAULT_SRC, help="pip spec installed on remote machines")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("args", nargs=argparse.REMAINDER, help="-- gpu-swarm command (e.g. launch -m gpu_swarm.examples.tiny_lm)")
    s.set_defaults(fn=cmd_fleet)
    s = fsub.add_parser("status", help="show fleet slots, events and estimated cost")
    s.add_argument("target")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_fleet)

    s = sub.add_parser("audit", help="verify job ledger, logs, fleet slots and estimate cost")
    s.add_argument("target")
    s.add_argument("--json", action="store_true")
    s.add_argument("--deep", action="store_true", help="also download and hash the final weights")
    s.add_argument("--tail", type=int, default=0, help="print the last N lines of each central log")
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("setup", help="guided account setup: required + free first, --paid for the rest")
    s.add_argument("providers", nargs="*", help="only these: hf wandb kaggle colab lightning ssh modal vast runpod skypilot")
    s.add_argument("--paid", action="store_true", help="also walk through paid providers")
    s.add_argument("--check", action="store_true", help="print the checklist only, no prompts")
    s.set_defaults(fn=cmd_setup)

    s = sub.add_parser("catalog", help="every GPU source on the internet gpu-swarm knows, and how each connects")
    s.add_argument("--kind", choices=["free", "credits", "marketplace", "cloud", "own"])
    s.add_argument("--route", choices=["native", "skypilot", "agent"])
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_catalog)

    s = sub.add_parser("agent", help="join a pool from this machine and run its tasks (outbound HTTPS only)")
    s.add_argument("--pool", required=True, help="pool repo (user/name) or file:///dir")
    s.add_argument("--name", help="agent name (default: platform-host-xxxx)")
    s.add_argument("--label", action="append", help="free-form label tasks can require (repeatable)")
    s.add_argument("--max-hours", type=float, default=None, help="leave after this long")
    s.add_argument("--heartbeat", type=float, default=120.0, help="seconds between heartbeats (each is a commit)")
    s.add_argument("--poll", type=float, default=30.0, help="seconds between looks for new tasks when idle")
    s.add_argument("--idle-minutes", type=float, default=15.0, help="leave after idling this long (0 = never)")
    s.add_argument("--usd-per-hour", type=float, default=None, help="what this machine costs (shown in pool status)")
    s.set_defaults(fn=cmd_agent)

    p = sub.add_parser("pool", help="one control plane for every GPU: agents join, tasks fan out")
    psub = p.add_subparsers(dest="pool_cmd", required=True)
    s = psub.add_parser("create", help="create a pool and print the line that connects a machine")
    s.add_argument("pool")
    s.add_argument("--src", default=DEFAULT_SRC)
    s = psub.add_parser("join", help="print the one-liner to paste on any machine / notebook")
    s.add_argument("pool")
    s.add_argument("--src", default=DEFAULT_SRC)
    s.add_argument("--label", action="append")
    s.add_argument("--notebook", action="store_true", help="Jupyter/Colab/Kaggle cell form")
    s = psub.add_parser("submit", help="add a task: a gpu-swarm command every matching agent runs")
    s.add_argument("pool")
    s.add_argument("--replicas", default="all", help="'all' (every matching agent, default) or N at a time")
    s.add_argument("--name", help="task id")
    s.add_argument("--shell", help="run a shell line instead of a gpu-swarm command ({agent} {pool} expand)")
    s.add_argument("--min-gpus", type=int)
    s.add_argument("--min-mem-gb", type=float, help="minimum VRAM per GPU")
    s.add_argument("--gpu-name", help="comma list of substrings, e.g. A100,H100")
    s.add_argument("--platform", help="comma list, e.g. kaggle,runpod")
    s.add_argument("--require-label", action="append")
    s.add_argument("--max-usd-per-hour", type=float)
    s.add_argument("--cpu-ok", action="store_true", help="CPU-only agents may run it too")
    s.add_argument("--max-attempts", type=int, default=2)
    s.add_argument("--priority", type=int, default=0)
    s.add_argument("args", nargs=argparse.REMAINDER)
    s = psub.add_parser("status", help="agents, GPUs, VRAM, $/h and tasks")
    s.add_argument("pool")
    s.add_argument("--json", action="store_true")
    s = psub.add_parser("close", help="close a task; agents running it stop at their next heartbeat")
    s.add_argument("pool")
    s.add_argument("task")
    for n, h in (("drain", "agents finish their task and exit (stops billing)"), ("resume", "clear drain"),
                 ("prune", "mark agents with lost heartbeats as gone")):
        s = psub.add_parser(n, help=h)
        s.add_argument("pool")
    s = psub.add_parser("up", help="start agents on every backend in the plan (free first, then paid in budget)")
    s.add_argument("pool")
    add_plan_flags(s)
    s.add_argument("--label", action="append")
    s.add_argument("--idle-minutes", type=float, default=10.0, help="agents on started machines leave when idle")
    s.add_argument("--src", default=DEFAULT_SRC)
    s.add_argument("--dry-run", action="store_true")
    for s in psub.choices.values():
        s.set_defaults(fn=cmd_pool)

    m = sub.add_parser("map", help="share a list of non-training work items across all backends")
    msub = m.add_subparsers(dest="map_cmd", required=True)
    s = msub.add_parser("create", help="create/extend a job: one item per input file and/or JSONL line")
    s.add_argument("target")
    s.add_argument("--run", required=True, help="shell template: {input} {out} {id} {args} {arg_<key>}")
    s.add_argument("--inputs", nargs="*", help="files; each becomes an item, uploaded to inputs/<id>/")
    s.add_argument("--items", help="JSONL file of arg dicts (optional 'id' key)")
    s.add_argument("--setup", default="", help="shell command run once per worker before its first item")
    s.add_argument("--lease-minutes", type=float, default=30, help="an item is requeued if its worker is silent this long")
    s.add_argument("--max-attempts", type=int, default=3)
    s.add_argument("--item-timeout-minutes", type=float, default=None)
    s = msub.add_parser("work", help="claim and run items until the queue is empty (or the budget ends)")
    s.add_argument("target")
    s.add_argument("--max-hours", type=float, default=None)
    s.add_argument("--wait", action="store_true", help="keep polling while other workers' items might be requeued")
    s.add_argument("--batch", type=int, default=1)
    s = msub.add_parser("status")
    s.add_argument("target")
    s.add_argument("--json", action="store_true")
    s.add_argument("-v", "--verbose", action="store_true")
    for n, h in (("requeue", "put failed and expired items back in the queue"),
                 ("stop", "workers stop claiming new items"), ("resume", "clear stop")):
        s = msub.add_parser(n, help=h)
        s.add_argument("target")
    s = msub.add_parser("fetch", help="download outputs/")
    s.add_argument("target")
    s.add_argument("--out", default="gpu-swarm-outputs")
    for s in msub.choices.values():
        s.set_defaults(fn=cmd_map)

    a = ap.parse_args(argv)
    if getattr(a, "args", None) and a.args[:1] == ["--"]:
        a.args = a.args[1:]
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
