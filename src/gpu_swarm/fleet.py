"""One job across every allocated GPU: launch, watch, log, and tear down.

The fleet controller runs the same gpu-swarm command on every slot in a
:class:`gpu_swarm.compute.Plan` at once, gives each session a disjoint GPU
shard (GPU_SWARM_GPU_BASE / GPU_SWARM_GPU_COUNT), records every transition in
fleet.json on the shared repo, and streams its own log to logs/fleet-<job>.log.
Workers themselves sync through async DiLoCo and ship their stdout to
logs/<worker>.log (see LogShipper in swarm.py).
"""

from __future__ import annotations

import random
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict

from . import compute
from .store import Conflict, open_store
from .swarm import LogShipper

FLEET_FILE = "fleet.json"


def _store(target: str):
    return open_store(target, state_file=FLEET_FILE)


def _cas_update(store, lock: threading.Lock, mutate: Callable[[dict], None], message: str):
    for attempt in range(12):
        snap = store.read()
        st = snap.state or {}
        mutate(st)
        try:
            store.commit(st, snap.rev, message=message)
            return st
        except Conflict:
            time.sleep(random.uniform(0.2, 0.8) * (1 + attempt / 5))
    return None


def _event(st: dict, event: str, **kw):
    ev = {"t": time.time(), "event": event, **kw}
    st.setdefault("events", []).append(ev)
    st["events"] = st["events"][-500:]
    return ev


def _slots_from_plan(plan: compute.Plan) -> list[dict]:
    slots = []
    base = 0
    for alloc in plan.allocations:
        for i in range(alloc.slots):
            slots.append({
                "id": f"{alloc.backend}-{i}",
                "backend": alloc.backend,
                "slot": i,
                "accelerator": alloc.accelerator,
                "accelerators": alloc.accelerators,
                "gpus": alloc.gpus_per_slot,
                "gpu_base": base,
                "usd_per_hour": alloc.usd_per_hour,
                "credits_per_hour": alloc.credits_per_hour,
                "paid": alloc.paid,
                "status": "pending",
                "rc": None,
                "started_at": None,
                "ended_at": None,
            })
            base += alloc.gpus_per_slot
    return slots


def _worker_args(args: list[str], target: str) -> list[str]:
    """Append --target for `launch` commands when the caller didn't pass it."""
    args = list(args)
    if args and args[0] == "launch" and "--target" not in args:
        args += ["--target", target]
    return args


def _request_swarm_stop(target: str):
    try:
        st_store = open_store(target)
        snap = st_store.read()
        if snap.state:
            st = snap.state
            st["stop"] = True
            try:
                st_store.commit(st, snap.rev, message="fleet: cancel -> stop workers at next sync")
            except Conflict:
                pass
    except Exception:  # noqa: BLE001 - best effort during shutdown
        pass


def up(target: str, args: list[str], plan: compute.Plan, src: str = compute.DEFAULT_SRC,
       dry_run: bool = False, log: Callable[[str], None] = print) -> int:
    """Run one job on every slot of plan. Returns 0 if at least one slot succeeded."""
    args = _worker_args(args, target)
    slots = _slots_from_plan(plan)
    if not slots:
        log("fleet: nothing to launch (empty plan)")
        return 1
    total_gpus = sum(s["gpus"] for s in slots)
    job_id = uuid.uuid4().hex[:10]
    if dry_run:
        log(f"fleet {job_id}: would run gpu-swarm {' '.join(args)} on {len(slots)} slot(s), {total_gpus} GPU(s)")
        for s in slots:
            log(f"  {s['id']:<14} {s['backend']:<10} {s['accelerator']:<18} {s['gpus']} GPU(s), "
                f"gpu_base={s['gpu_base']}, max {plan.max_hours} h")
        return 0

    store = _store(target)
    state_lock = threading.Lock()
    shipper = LogShipper(store, f"logs/fleet-{job_id}.log", flush_s=20.0)
    print_lock = threading.Lock()

    def say(msg: str):
        with print_lock:
            log(msg)
            shipper.write(msg + "\n")

    def update(fn, message):
        return _cas_update(store, state_lock, fn, message)

    def init_state(st):
        st.clear()
        st.update({
            "kind": "fleet",
            "job_id": job_id,
            "target": target,
            "command": args,
            "started_at": time.time(),
            "max_hours": plan.max_hours,
            "budget_usd": plan.budget_usd,
            "total_gpus": total_gpus,
            "status": "running",
            "plan": {
                "allocations": [asdict(a) for a in plan.allocations],
                "skipped": plan.skipped,
                "max_hours": plan.max_hours,
                "budget_usd": plan.budget_usd,
            },
            "slots": {s["id"]: s for s in slots},
            "events": [],
        })
        _event(st, "created", job_id=job_id, gpus=total_gpus, slots=[s["id"] for s in slots])

    if update(init_state, f"fleet: create job {job_id} ({total_gpus} GPUs)") is None:
        log("fleet: could not write fleet.json (repo busy)")
        shipper.close()
        return 1
    say(f"fleet {job_id}: {len(slots)} slot(s), {total_gpus} GPU(s), max {plan.max_hours} h -> {target}")
    say(compute.format_plan(plan))

    threads: list[threading.Thread] = []

    def run_slot(slot: dict):
        sid = slot["id"]
        started = time.time()

        def slot_log(msg):
            for line in str(msg).splitlines() or [""]:
                say(f"[{sid}] {line}")

        def mark_started(st):
            s = st.get("slots", {}).get(sid)
            if s is not None:
                s.update(status="running", started_at=started)
            _event(st, "slot_started", slot=sid, backend=slot["backend"], accelerator=slot["accelerator"])

        update(mark_started, f"fleet: start {sid}")
        env = {
            "GPU_SWARM_JOB_ID": job_id,
            "GPU_SWARM_GPU_BASE": str(slot["gpu_base"]),
            "GPU_SWARM_GPU_COUNT": str(total_gpus),
            "GPU_SWARM_SHARD_COUNT": str(len(slots)),
        }
        rc = 1
        err = ""
        try:
            b = compute.BACKENDS[slot["backend"]]
            rc = b.acquire(args, plan.max_hours, slot["accelerators"], slot_log, src, False,
                           slot=slot["slot"], extra_env=env)
        except Exception as e:  # noqa: BLE001
            err = f"{e.__class__.__name__}: {e}"
            slot_log(f"ERROR {err}")
            rc = 1
        ended = time.time()

        def mark_done(st):
            s = st.get("slots", {}).get(sid)
            if s is not None:
                s.update(status="done" if rc == 0 else ("cancelled" if rc == 130 else "failed"),
                         rc=int(rc), started_at=s.get("started_at") or started, ended_at=ended)
                if err:
                    s["error"] = err
            _event(st, "slot_finished", slot=sid, rc=int(rc), seconds=round(ended - started, 1))

        update(mark_done, f"fleet: {sid} finished rc={rc}")
        slot_log(f"exit code {rc} after {ended - started:.0f}s")

    for slot in slots:
        t = threading.Thread(target=run_slot, args=(slot,), name=f"fleet-{slot['id']}", daemon=False)
        threads.append(t)
        t.start()

    cancelled = False
    while any(t.is_alive() for t in threads):
        if compute.CANCEL.is_set() and not cancelled:
            cancelled = True
            say("fleet: cancel requested - asking workers to stop at their next sync and tearing down machines")
            _request_swarm_stop(target)
        time.sleep(0.5)

    statuses = []
    snap = store.read()
    st = snap.state or {}
    for s in st.get("slots", {}).values():
        statuses.append(int(s.get("rc") if s.get("rc") is not None else 1))

    if cancelled:
        final = "cancelled"
    elif statuses and all(rc == 0 for rc in statuses):
        final = "completed"
    elif any(rc == 0 for rc in statuses):
        final = "partial"
    else:
        final = "failed"

    def finish(st):
        st["status"] = final
        st["ended_at"] = time.time()
        _event(st, "finished", status=final)

    update(finish, f"fleet: {final}")
    say(f"fleet {job_id}: {final} ({sum(1 for r in statuses if r == 0)}/{len(statuses)} slots ok)")
    shipper.close()
    if cancelled:
        return 130
    return 0 if any(rc == 0 for rc in statuses) else 1


def _ago(t):
    if not t:
        return "-"
    s = time.time() - t
    for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
        if s >= n:
            return f"{s / n:.1f}{unit} ago"
    return f"{s:.0f}s ago"


def format_status(st: dict) -> str:
    if not st:
        return "no fleet run here yet"
    dur = (st.get("ended_at") or time.time()) - st.get("started_at", time.time())
    lines = [f"fleet {st.get('job_id', '?')}  [{st.get('status', '?')}]  target {st.get('target', '?')}  "
             f"{dur / 60:.1f} min  {st.get('total_gpus', 0)} GPU(s) planned"]
    lines.append(f"command: gpu-swarm {' '.join(st.get('command', []))}")
    lines.append(f"\n{'slot':<14}{'backend':<11}{'accelerator':<18}{'gpus':>5}{'status':<10}{'rc':>4}"
                 f"{'duration':>10}  rate")
    for sid, s in st.get("slots", {}).items():
        d = ((s.get("ended_at") or time.time()) - s["started_at"]) if s.get("started_at") else 0
        rate = ""
        if s.get("usd_per_hour"):
            rate = f"${s['usd_per_hour']:.2f}/h est ${s['usd_per_hour'] * d / 3600:.2f}"
        elif s.get("credits_per_hour"):
            rate = f"~{s['credits_per_hour']:.2f} CU/h est {s['credits_per_hour'] * d / 3600:.2f} CU"
        lines.append(f"{sid:<14}{s.get('backend', ''):<11}{s.get('accelerator', ''):<18}{s.get('gpus', 0):>5}"
                     f"{s.get('status', ''):<10}{str(s.get('rc') if s.get('rc') is not None else '-'):>4}"
                     f"{d / 60:>9.1f}m  {rate}")
    if st.get("events"):
        lines.append("\nrecent events:")
        for ev in st["events"][-8:]:
            lines.append(f"  {_ago(ev.get('t')):<9} {ev.get('event')} " +
                         " ".join(f"{k}={v}" for k, v in ev.items() if k not in ("t", "event")))
    return "\n".join(lines)
