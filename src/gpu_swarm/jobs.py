"""`gpu-swarm map`: share a list of work items across every backend you have.

A job is one HF Hub repo (or ``file:///dir``) holding:

    queue.json             items {id: status, worker, lease_until, attempts, error}, the command, setup
    inputs/<id>/<file>     uploaded input files (optional; items can also be pure JSON args)
    outputs/<id>/...       whatever the command wrote to {out}

Workers claim items with a compare-and-swap commit, renew a lease while working,
and commit outputs and status in one CAS commit. An item whose lease expires
(the worker died, or its session was killed) goes back in the queue. After
``max_attempts`` failures it is marked failed.

The command is a shell template run once per item, with placeholders:
    {input}   local path of the item's input file ("" if none)
    {out}     empty directory; everything written here is uploaded to outputs/<id>/
    {id}      item id
    {args}    the item's JSON args, shell-quoted
    {arg_*}   one item arg, e.g. {arg_seed}
"""

from __future__ import annotations

import json
import os
import random
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from . import platforms
from .store import Conflict, open_store

QUEUE_FILE = "queue.json"


def _store(target):
    return open_store(target, state_file=QUEUE_FILE)


def _cas(store, mutate, files_fn=None, message="", retries=50, sleep_s=1.0):
    """Read-modify-write with retry. ``mutate(state) -> result`` (or raise _Abort)."""
    for attempt in range(retries):
        snap = store.read()
        st = json.loads(json.dumps(snap.state))
        result = mutate(st)
        if result is _NOOP:
            return None, snap
        files = files_fn(st) if files_fn else None
        try:
            store.commit(st, snap.rev, files=files, message=message)
            return result, snap
        except Conflict:
            time.sleep(random.uniform(0.2, 1.0) * sleep_s * (1 + attempt / 10))
    raise RuntimeError(f"gave up after {retries} commit races ({message})")


_NOOP = object()


# ---------------------------------------------------------------- create / inspect

def create(target: str, cmd: str, inputs: list[str] | None = None, items: list[dict] | None = None,
           setup: str = "", lease_s: int = 1800, max_attempts: int = 3, item_timeout_s: int | None = None,
           gpu: bool = True) -> dict:
    """Create (or extend) a job. ``inputs``: files, one item each. ``items``: dicts with optional 'id'."""
    store = _store(target)
    new_items, files = {}, {}
    for path in inputs or []:
        p = Path(path)
        iid = _unique_id(p.stem, new_items)
        new_items[iid] = {"input": f"inputs/{iid}/{p.name}", "args": {}}
        files[f"inputs/{iid}/{p.name}"] = str(p)
    for i, it in enumerate(items or []):
        it = dict(it)
        iid = _unique_id(str(it.pop("id", f"item{i:05d}")), new_items)
        new_items[iid] = {"input": None, "args": it}

    def mutate(st):
        if not st:
            st.update({"kind": "map", "created_at": time.time(), "items": {}, "workers": {}})
        st.update({"cmd": cmd, "setup": setup, "lease_s": lease_s, "max_attempts": max_attempts,
                   "item_timeout_s": item_timeout_s, "gpu": gpu})
        added = 0
        for iid, it in new_items.items():
            if iid not in st["items"]:
                st["items"][iid] = {**it, "status": "pending", "attempts": 0}
                added += 1
        return added

    added, _ = _cas(store, mutate, files_fn=lambda st: files, message=f"map: create/extend (+{len(new_items)} items)")
    return {"added": added, "total": len(new_items), "url": store.url}


def _unique_id(base: str, taken: dict) -> str:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in base)[:80] or "item"
    iid, n = safe, 1
    while iid in taken:
        n += 1
        iid = f"{safe}-{n}"
    return iid


def summary(state: dict, now: float | None = None) -> dict:
    now = now or time.time()
    c = {"pending": 0, "running": 0, "expired": 0, "done": 0, "failed": 0}
    for it in state.get("items", {}).values():
        if it["status"] == "claimed":
            c["running" if it.get("lease_until", 0) > now else "expired"] += 1
        else:
            c[it["status"]] += 1
    return c


def claimable(it: dict, max_attempts: int, now: float) -> bool:
    if it["status"] == "pending":
        return it["attempts"] < max_attempts
    if it["status"] == "claimed" and it.get("lease_until", 0) <= now:  # worker died
        return it["attempts"] < max_attempts
    return False


def requeue(target: str, failed: bool = True, expired: bool = True) -> int:
    def mutate(st):
        now, n = time.time(), 0
        for it in st["items"].values():
            dead = it["status"] == "claimed" and it.get("lease_until", 0) <= now
            if (failed and it["status"] == "failed") or (expired and dead):
                it.update(status="pending", attempts=0, worker=None)
                n += 1
        return n if n else _NOOP

    n, _ = _cas(_store(target), mutate, message="map: requeue")
    return n or 0


def fetch(target: str, out_dir: str) -> str:
    if target.startswith("file://"):
        src = Path(target[len("file://"):]) / "tree" / "outputs"
        shutil.copytree(src, Path(out_dir) / "outputs", dirs_exist_ok=True)
        return out_dir
    from huggingface_hub import snapshot_download

    return snapshot_download(target, allow_patterns=["outputs/*", QUEUE_FILE], local_dir=out_dir,
                             token=os.environ.get("HF_TOKEN"))


# ---------------------------------------------------------------- worker

class Worker:
    def __init__(self, target: str, name: str | None = None, max_hours: float | None = None,
                 wait: bool = False, poll_s: float = 30, batch: int = 1, log=print):
        self.store = _store(target)
        self.target = target
        plat = platforms.detect()
        self.name = name or (f"{os.environ['GPU_SWARM_AGENT']}-{uuid.uuid4().hex[:4]}" if os.environ.get("GPU_SWARM_AGENT")
                             else f"{plat}-{socket.gethostname()[:12]}-{uuid.uuid4().hex[:4]}")
        self.meta = {"platform": plat, "gpu": platforms.gpu_label()}
        self.deadline = time.time() + max_hours * 3600 if max_hours else None
        self.wait, self.poll_s, self.batch, self.log = wait, poll_s, batch, log
        self._lock = threading.Lock()  # one CAS writer at a time inside this process
        self._mine: set[str] = set()
        self._stop_hb = threading.Event()

    def _time_left(self) -> float:
        return float("inf") if self.deadline is None else self.deadline - time.time()

    def claim(self) -> tuple[list[tuple[str, dict]], dict]:
        """Claim up to ``batch`` items. Returns ([(id, item)], job settings)."""
        def mutate(st):
            now = time.time()
            if not st or st.get("stop"):
                return _NOOP
            ma = st["max_attempts"]
            free = [i for i, it in st["items"].items() if claimable(it, ma, now)]
            if not free:
                return _NOOP
            # Random pick among the first few, so concurrent workers rarely race for the same item.
            free.sort(key=lambda i: (st["items"][i]["status"] != "claimed", i))
            pick = random.sample(free[: max(8, self.batch * 4)], min(self.batch, len(free)))
            for i in pick:
                it = st["items"][i]
                if it["status"] == "claimed":
                    it.setdefault("history", []).append({"worker": it.get("worker"), "event": "lease expired"})
                it.update(status="claimed", worker=self.name, lease_until=now + st["lease_s"],
                          attempts=it["attempts"] + 1, claimed_at=now)
            w = st.setdefault("workers", {}).setdefault(self.name, {**self.meta, "done": 0, "failed": 0})
            w["last_seen"] = now
            settings = {k: st.get(k) for k in ("cmd", "setup", "lease_s", "item_timeout_s", "max_attempts")}
            return [(i, dict(st["items"][i])) for i in pick], settings

        with self._lock:
            res, _ = _cas(self.store, mutate, message=f"map: {self.name} claims")
        if res is None:
            return [], {}
        self._mine.update(i for i, _ in res[0])
        return res

    def _heartbeat(self, lease_s: float):
        while not self._stop_hb.wait(max(10, lease_s / 3)):
            if not self._mine:
                continue

            def mutate(st):
                now, touched = time.time(), 0
                for i in list(self._mine):
                    it = st["items"].get(i)
                    if it and it["status"] == "claimed" and it.get("worker") == self.name:
                        it["lease_until"] = now + st["lease_s"]
                        touched += 1
                st.get("workers", {}).get(self.name, {})["last_seen"] = now
                return touched if touched else _NOOP

            try:
                with self._lock:
                    _cas(self.store, mutate, message=f"map: {self.name} heartbeat", retries=10)
            except Exception as e:  # noqa: BLE001 - keep working; lease may lapse and item gets redone
                self.log(f"[{self.name}] heartbeat failed: {e}")

    def _finish(self, iid: str, ok: bool, out_dir: Path | None, error: str = ""):
        files = {}
        if ok and out_dir is not None:
            for p in out_dir.rglob("*"):
                if p.is_file():
                    files[f"outputs/{iid}/{p.relative_to(out_dir)}"] = str(p)

        def mutate(st):
            it = st["items"][iid]
            if it["status"] == "done":  # someone else finished it after our lease lapsed
                return _NOOP
            w = st["workers"].setdefault(self.name, {**self.meta, "done": 0, "failed": 0})
            w["last_seen"] = time.time()
            if ok:
                it.update(status="done", worker=self.name, finished_at=time.time(), n_outputs=len(files),
                          error=None, lease_until=None)
                w["done"] += 1
            else:
                it["error"] = error[-2000:]
                it["status"] = "failed" if it["attempts"] >= st["max_attempts"] else "pending"
                it["lease_until"] = None
                w["failed"] += 1
            return True

        with self._lock:
            _cas(self.store, mutate, files_fn=lambda st: files if ok else None,
                 message=f"map: {iid} {'done' if ok else 'failed'} by {self.name}")
        self._mine.discard(iid)

    def run_item(self, iid: str, item: dict, settings: dict, rev_hint: str | None = None) -> bool:
        work = Path(tempfile.mkdtemp(prefix=f"gpu-swarm-{iid}-"))
        out = work / "out"
        out.mkdir()
        inp = ""
        if item.get("input"):
            snap = self.store.read()
            got = self.store.download([item["input"]], snap.rev, strict=False)
            inp = got[item["input"]]
        fmt = {"input": inp, "out": str(out), "id": iid, "args": shlex.quote(json.dumps(item.get("args", {})))}
        fmt.update({f"arg_{k}": v for k, v in item.get("args", {}).items()})
        cmd = settings["cmd"].format(**fmt)
        timeout = settings.get("item_timeout_s")
        if self.deadline is not None:
            timeout = min(timeout or 1e12, max(60, self._time_left()))
        self.log(f"[{self.name}] {iid}: {cmd}")
        t0 = time.time()
        try:
            r = subprocess.run(cmd, shell=True, cwd=work, capture_output=True, text=True, timeout=timeout)
            ok, err = r.returncode == 0, (r.stdout[-1000:] + "\n" + r.stderr[-3000:])
        except subprocess.TimeoutExpired:
            ok, err = False, f"timed out after {timeout:.0f}s"
        self.log(f"[{self.name}] {iid}: {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f}s"
                 + ("" if ok else f"\n{err[-800:]}"))
        self._finish(iid, ok, out, err)
        shutil.rmtree(work, ignore_errors=True)
        return ok

    def loop(self) -> dict:
        stats = {"done": 0, "failed": 0}
        hb = None
        setup_done = False
        try:
            while self._time_left() > 120:
                claimed, settings = self.claim()
                if not claimed:
                    st = self.store.read().state
                    c = summary(st)
                    if st.get("stop") or not self.wait or (c["running"] == 0 and c["expired"] == 0 and c["pending"] == 0):
                        self.log(f"[{self.name}] nothing left to claim: {c}")
                        break
                    time.sleep(self.poll_s)
                    continue
                if not setup_done:
                    if settings.get("setup"):
                        self.log(f"[{self.name}] setup: {settings['setup']}")
                        subprocess.run(settings["setup"], shell=True, check=True)
                    setup_done = True
                if hb is None:
                    hb = threading.Thread(target=self._heartbeat, args=(settings["lease_s"],), daemon=True)
                    hb.start()
                for iid, item in claimed:
                    stats["done" if self.run_item(iid, item, settings) else "failed"] += 1
        finally:
            self._stop_hb.set()
            for iid in list(self._mine):  # hand back anything still claimed (e.g. budget ran out)
                self._release(iid)
        return stats

    def _release(self, iid):
        def mutate(st):
            it = st["items"][iid]
            if it["status"] != "claimed" or it.get("worker") != self.name:
                return _NOOP
            it.update(status="pending", lease_until=None, attempts=max(0, it["attempts"] - 1))
            return True

        with self._lock:
            _cas(self.store, mutate, message=f"map: {self.name} releases {iid}")
        self._mine.discard(iid)
