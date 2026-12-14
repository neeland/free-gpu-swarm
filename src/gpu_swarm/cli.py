"""gpu-swarm command line: doctor, status, stop/resume, launch, kaggle, lightning."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time

from . import platforms
from .secrets import load_secrets
from .store import open_store

DEFAULT_SRC = os.environ.get("GPU_SWARM_SRC", "git+https://github.com/neeland/gpu-swarm")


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
        import torch  # noqa: F401
        import accelerate  # noqa: F401

        print("train extras: ok")
    except ImportError:
        print("train extras: missing -> pip install 'gpu-swarm[train]'")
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
    print(f"\n{'worker':<34}{'platform':<12}{'gpu':<14}{'merges':>7}{'tokens':>14}  last seen")
    for name, w in sorted(st.get("workers", {}).items(), key=lambda kv: -kv[1].get("last_seen", 0)):
        print(f"{name:<34}{w['platform']:<12}{w['gpu']:<14}{w['merges']:>7}{w['tokens']:>14,}  {_ago(w.get('last_seen'))}")
    print("\nrecent merges:")
    for h in st.get("history", [])[-a.last:]:
        loss = f"{h['loss']:.4f}" if h.get("loss") is not None else "-"
        print(f"  v{h['version']:<6} {h['worker']:<34} stale={h['staleness']:<3} w={h['weight']:<7} "
              f"tok={h['tokens']:<12,} loss={loss}  {_ago(h['t'])}")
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
    names = _backends(a.on) if a.on else [s.backend for s in avail() if s.ready and BACKENDS[s.backend].automated
                                          and s.backend != "local"]
    if not names:
        print("no automated backend is ready; run `gpu-swarm avail`")
        return 1
    if a.sync_lightning_secrets and "lightning" in names:
        Lightning().sync_secrets(print)
    accs = {}
    for spec_ in a.gpus or []:
        backend, _, lst = spec_.partition("=")
        accs[backend] = [x for x in lst.split(",") if x]
    print(f"acquiring on {names} for at most {a.max_hours} h each: gpu-swarm {shlex.join(a.args)}")
    res = acquire(a.args, names, a.max_hours, accs, a.src, a.dry_run)
    print("results:", res)
    return 0 if any(rc == 0 for rc in res.values()) else 1


def cmd_map(a):
    from . import jobs

    load_secrets()
    if a.map_cmd == "create":
        items = [json.loads(l) for l in open(a.items) if l.strip()] if a.items else None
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


def main(argv=None):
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
    s.add_argument("--backends", help="comma list (default: all): local,kaggle,colab,lightning,hf_zerogpu,paperspace")
    s.add_argument("--probe", action="store_true", help="actually start+stop the cheapest GPU to prove it (may cost credits)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_avail)

    s = sub.add_parser("acquire", help="get GPUs on several backends at once and run a gpu-swarm command on each")
    s.add_argument("--on", help="comma list of backends (default: every automated backend that's ready)")
    s.add_argument("--max-hours", type=float, default=2.0, help="hard cap per backend; machines are always stopped")
    s.add_argument("--gpus", action="append", metavar="BACKEND=GPU1,GPU2",
                   help="fallback order, e.g. colab=A100,L4,T4  lightning=L4,T4  kaggle=NvidiaTeslaT4")
    s.add_argument("--src", default=DEFAULT_SRC, help="pip spec the remote machines install gpu-swarm from")
    s.add_argument("--sync-lightning-secrets", action="store_true",
                   help="copy local HF_TOKEN/WANDB_API_KEY into Lightning teamspace secrets")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("args", nargs=argparse.REMAINDER, help="-- gpu-swarm command to run remotely")
    s.set_defaults(fn=cmd_acquire)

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
