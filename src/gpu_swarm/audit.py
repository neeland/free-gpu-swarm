"""Audit a gpu-swarm job: workers, merges, tokens, logs, fleet slots, costs.

Reads swarm.json and fleet.json from the job repo (plus the Hub commit
history), checks the ledger is internally consistent, and optionally hashes
the final model and tails the central worker logs.
"""

from __future__ import annotations

import hashlib
import itertools
import time
from pathlib import Path

from . import fleet
from .store import open_store
from .swarm import GLOBAL_WEIGHTS, MOMENTUM


def _hash_file(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def build_audit(target: str, deep: bool = False, tail: int = 0) -> dict:
    swarm_store = open_store(target)
    snap = swarm_store.read()
    state = snap.state or {}
    files = sorted(snap.files)
    fleet_state = {}
    try:
        fleet_state = open_store(target, state_file=fleet.FLEET_FILE).read().state or {}
    except Exception:  # noqa: BLE001
        fleet_state = {}

    checks: list[dict] = []
    warnings: list[str] = []

    def check(name: str, ok: bool, detail: str = ""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    if not state:
        check("swarm state present", False, "no swarm.json in repo")
        return {"target": target, "ok": False, "checks": checks, "warnings": warnings}

    workers = state.get("workers", {})
    history = state.get("history", [])
    merges = int(state.get("merges", 0))
    tokens = int(state.get("tokens", 0))
    version = int(state.get("version", 0))

    # ---- ledger consistency
    check("token total matches workers", sum(int(w.get("tokens", 0)) for w in workers.values()) == tokens,
          f"state={tokens:,} workers_sum={sum(int(w.get('tokens', 0)) for w in workers.values()):,}")
    check("merge count matches workers", sum(int(w.get("merges", 0)) for w in workers.values()) == merges,
          f"state={merges} workers_sum={sum(int(w.get('merges', 0)) for w in workers.values())}")
    if history:
        versions = [int(h.get("version", -1)) for h in history]
        check("merge versions increasing", all(b > a for a, b in itertools.pairwise(versions)),
              f"{versions[0]}..{versions[-1]}")
        check("last merge is current version", versions[-1] == version, f"history={versions[-1]} state={version}")
        unknown = sorted({h.get("worker") for h in history if h.get("worker") not in workers})
        check("all merge authors are known workers", not unknown, ", ".join(map(str, unknown)))
    if merges <= len(history):
        check("history covers all merges", len(history) == merges, f"history={len(history)} merges={merges}")
        ht = sum(int(h.get("tokens", 0)) for h in history)
        check("history tokens match total", ht == tokens, f"history={ht:,} state={tokens:,}")
    else:
        warnings.append(f"history truncated: {len(history)} of {merges} merges kept")
    check("final weights present", GLOBAL_WEIGHTS in files, GLOBAL_WEIGHTS)
    if merges > 0:
        check("outer momentum present", MOMENTUM in files, MOMENTUM)

    # ---- logs / artifacts
    log_files = [f for f in files if f.startswith("logs/") and f.endswith(".log")]
    worker_logs = {f for f in log_files if f.startswith("logs/") and f.count("/") == 1
                   and not Path(f).name.startswith("fleet-")}
    missing_logs = [n for n in workers if f"logs/{n}.log" not in worker_logs]
    if worker_logs:
        check("every worker shipped a log", not missing_logs,
              "missing: " + ", ".join(missing_logs[:5]) if missing_logs else f"{len(worker_logs)} logs")
    else:
        warnings.append("no worker logs in repo (older gpu-swarm version?)")

    # ---- worker table
    worker_rows = []
    now = time.time()
    for name, w in sorted(workers.items(), key=lambda kv: kv[1].get("first_seen", 0)):
        worker_rows.append({
            "worker": name, "platform": w.get("platform"), "gpu": w.get("gpu"),
            "gpu_count": w.get("gpu_count"), "shard": w.get("shard"),
            "merges": w.get("merges", 0), "tokens": w.get("tokens", 0),
            "first_seen": w.get("first_seen"), "last_seen": w.get("last_seen"),
            "log": f"logs/{name}.log" if f"logs/{name}.log" in files else None,
        })

    # ---- fleet + cost
    fleet_rows = []
    est_usd = 0.0
    est_credits = 0.0
    if fleet_state.get("kind") == "fleet":
        for sid, s in fleet_state.get("slots", {}).items():
            started = s.get("started_at") or fleet_state.get("started_at")
            ended = s.get("ended_at") or now
            hours = max(0.0, (ended - started) / 3600) if started else 0.0
            usd = hours * float(s.get("usd_per_hour") or 0)
            cu = hours * float(s.get("credits_per_hour") or 0) if s.get("credits_per_hour") else 0.0
            est_usd += usd
            est_credits += cu
            fleet_rows.append({"slot": sid, "backend": s.get("backend"), "accelerator": s.get("accelerator"),
                               "gpus": s.get("gpus"), "status": s.get("status"), "rc": s.get("rc"),
                               "minutes": round(hours * 60, 1), "est_usd": round(usd, 3),
                               "est_credits": round(cu, 2) if cu else None})
        check("fleet has slots", bool(fleet_rows), f"{len(fleet_rows)} slot(s)")
        ok_slots = sum(1 for r in fleet_rows if r["rc"] == 0)
        if fleet_state.get("status") == "completed":
            check("fleet completed all slots", all(r["rc"] == 0 for r in fleet_rows),
                  f"{ok_slots}/{len(fleet_rows)} ok")
        elif fleet_state.get("status") in ("partial", "failed"):
            check("fleet had successful slots", ok_slots > 0, f"{ok_slots}/{len(fleet_rows)} ok")

    # ---- deep verification
    deep_info = {}
    if deep:
        try:
            got = swarm_store.download([GLOBAL_WEIGHTS], snap.rev)
            digest, size = _hash_file(got[GLOBAL_WEIGHTS])
            deep_info["final_weights_sha256"] = digest
            deep_info["final_weights_bytes"] = size
            check("download final weights", size > 0, f"{size:,} bytes sha256={digest[:16]}…")
        except Exception as e:  # noqa: BLE001
            check("download final weights", False, str(e))

    log_tails = {}
    if tail and log_files:
        try:
            got = swarm_store.download(log_files, snap.rev, strict=False)
            for p in log_files:
                text = Path(got[p]).read_text(errors="replace").splitlines()
                log_tails[p] = "\n".join(text[-tail:])
        except Exception as e:  # noqa: BLE001
            warnings.append(f"could not download logs: {e}")

    commits = []
    try:
        commits = swarm_store.commits(10)
    except Exception:  # noqa: BLE001
        pass

    report = {
        "target": target,
        "target_url": swarm_store.url,
        "ok": all(c["ok"] for c in checks),
        "generated_at": time.time(),
        "version": version,
        "tokens": tokens,
        "merges": merges,
        "stop": bool(state.get("stop")),
        "done": bool(state.get("done")),
        "created_at": state.get("created_at"),
        "max_tokens": state.get("max_tokens"),
        "hparams": state.get("hparams", {}),
        "outer": state.get("outer", {}),
        "shard_count": state.get("shard_count"),
        "workers": worker_rows,
        "history": history,
        "logs": log_files,
        "files": files,
        "fleet": {"status": fleet_state.get("status"), "job_id": fleet_state.get("job_id"),
                  "started_at": fleet_state.get("started_at"), "ended_at": fleet_state.get("ended_at"),
                  "command": fleet_state.get("command"), "slots": fleet_rows,
                  "events": fleet_state.get("events", [])[-20:],
                  "est_usd": round(est_usd, 3),
                  "est_credits": round(est_credits, 2) if est_credits else None},
        "checks": checks,
        "warnings": warnings,
        "commits": commits,
        "deep": deep_info,
        "log_tails": log_tails,
    }
    return report


def format_audit(r: dict) -> str:
    if "workers" not in r:
        return f"AUDIT {r['target']}: FAILED\n" + "\n".join(f"  FAIL {c['name']}: {c['detail']}"
                                                             for c in r.get("checks", []))
    lines = []
    verdict = "PASS" if r["ok"] else "FAIL"
    dur = ""
    if r.get("fleet", {}).get("started_at"):
        end = r["fleet"].get("ended_at") or time.time()
        dur = f"  duration {(end - r['fleet']['started_at']) / 60:.1f} min"
    lines.append(f"AUDIT {r['target']}  [{verdict}]  version {r['version']}  "
                 f"tokens {r['tokens']:,}  merges {r['merges']}{dur}")
    lines.append(f"repo: {r.get('target_url')}")
    if r.get("hparams"):
        h = r["hparams"]
        lines.append(f"job: model={h.get('model', '-')} dataset={h.get('dataset', '-')} "
                     f"seq={h.get('seq_len', '-')} gbatch={h.get('global_batch', '-')} "
                     f"max_tokens={r.get('max_tokens')}")
    lines.append(f"\n{'worker':<36}{'platform':<11}{'gpu':<14}{'shard':>5}{'merges':>7}{'tokens':>14}  log")
    for w in r["workers"]:
        lines.append(f"{w['worker']:<36}{str(w['platform']):<11}{str(w['gpu']):<14}"
                     f"{str(w['shard']):>5}{w['merges']:>7}{w['tokens']:>14,}  {w['log'] or '-'}")
    if r.get("fleet", {}).get("slots"):
        f = r["fleet"]
        lines.append(f"\nfleet {f.get('job_id')} [{f.get('status')}]  est ${f.get('est_usd', 0):.2f}"
                     + (f" / {f.get('est_credits')} CU" if f.get("est_credits") else ""))
        for s in f["slots"]:
            lines.append(f"  {s['slot']:<14}{str(s['backend']):<11}{str(s['accelerator']):<18}"
                         f"{s['gpus']} gpu  {s['status']:<9} rc={s['rc']}  {s['minutes']}m"
                         + (f"  ${s['est_usd']:.2f}" if s.get("est_usd") else "")
                         + (f"  {s['est_credits']} CU" if s.get("est_credits") else ""))
    lines.append("\nchecks:")
    for c in r["checks"]:
        lines.append(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['name']}" + (f"  ({c['detail']})" if c.get("detail") else ""))
    for w in r.get("warnings", []):
        lines.append(f"  WARN  {w}")
    if r.get("deep"):
        lines.append(f"\ndeep: {r['deep']}")
    if r.get("log_tails"):
        lines.append("\nlog tails:")
        for p, t in r["log_tails"].items():
            lines.append(f"--- {p} ---\n{t}")
    if r.get("commits"):
        lines.append("\nrecent commits:")
        for c in r["commits"][:8]:
            lines.append(f"  {str(c.get('id'))[:10]}  {c.get('title')}")
    return "\n".join(lines)


def audit(target: str, deep: bool = False, tail: int = 0) -> dict:
    return build_audit(target, deep=deep, tail=tail)
