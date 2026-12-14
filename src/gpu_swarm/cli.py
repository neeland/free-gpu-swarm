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
    from .launchers.lightning import run

    return run(a)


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
    s.add_argument("--machine-shape", default=None,
                   help="Kaggle machine shape, e.g. NvidiaTeslaT4 (omit to use the kernel's current setting)")
    s.add_argument("--dry-run", action="store_true", help="write the kernel folder but don't push")
    s.add_argument("args", nargs=argparse.REMAINDER, help="-- args for the training script")
    s.set_defaults(fn=cmd_kaggle)

    s = sub.add_parser("lightning", help="start a Lightning Studio on a GPU and run a worker in it")
    s.add_argument("--studio", default="gpu-swarm-worker")
    s.add_argument("--teamspace", default=None)
    s.add_argument("--user", default=None)
    s.add_argument("--machine", default="T4", help="lightning_sdk Machine name: T4, L4, A10G ...")
    s.add_argument("--src", default=DEFAULT_SRC)
    s.add_argument("--keep-running", action="store_true", help="don't stop the studio when the worker exits")
    s.add_argument("args", nargs=argparse.REMAINDER, help="-- args for the built-in tiny_lm example")
    s.set_defaults(fn=cmd_lightning)

    a = ap.parse_args(argv)
    if getattr(a, "args", None) and a.args[:1] == ["--"]:
        a.args = a.args[1:]
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
