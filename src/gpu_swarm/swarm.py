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
import tempfile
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
    staleness_power: float = 0.5
    max_tokens: int | None = None            # whole swarm stops at this many global tokens
    worker_name: str | None = None
    check_every: int = 10                    # steps between (cheap, collective) clock checks
    max_retries: int = 30
    retry_sleep_s: float = 3.0               # mean back-off after losing a commit race
    clock: callable = field(default=time.time, repr=False)


@dataclass
class JoinInfo:
    version: int
    tokens: int
    created: bool
    done: bool


class Swarm:
    def __init__(self, config: SwarmConfig, hparams: dict | None = None):
        self.cfg = config
        self.hparams = hparams or {}
        self.platform = platforms.detect()
        self.gpu = platforms.gpu_label()
        self.name = config.worker_name or f"{self.platform}-{socket.gethostname()[:12]}-{uuid.uuid4().hex[:4]}"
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

    # ------------------------------------------------------------ lifecycle

    def join(self, model, tokenizer=None) -> JoinInfo:
        """Load the global weights into ``model`` (or seed the swarm with ``model``)."""
        info = None
        if is_main():
            load_secrets()
            self.store = open_store(self.cfg.target)
            info = self._join_main(model, tokenizer)
            self._init_wandb()
        info = _broadcast(info)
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
        """Final sync, then close the W&B run. Call on every rank."""
        if self._steps_since_sync:
            self.sync(model)
        if is_main() and self.run is not None:
            self.run.summary["stopped_reason"] = self.stopped_reason or "finished"
            self.run.finish()

    def log(self, metrics: dict):
        if is_main() and self.run is not None:
            self.run.log({**metrics, "swarm/global_tokens": self.global_tokens + self._tokens_since_sync,
                          "swarm/version": self.base_version})

    # ------------------------------------------------------------ main-rank internals

    def _worker_entry(self, state: dict, now: float) -> dict:
        w = state.setdefault("workers", {}).setdefault(self.name, {
            "platform": self.platform, "gpu": self.gpu, "first_seen": now, "merges": 0, "tokens": 0,
        })
        w["last_seen"] = now
        return w

    def _active_workers(self, state: dict, now: float) -> int:
        window = 2 * (self.cfg.sync_every_s or 3600)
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
                self._worker_entry(st, now)
                self.store.commit(st, snap.rev, message=f"join {self.name} ({self.platform}, {self.gpu})")
                return JoinInfo(st["version"], st["tokens"], False, bool(st.get("done") or st.get("stop")))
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
            except Exception:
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
                      "nesterov": self.cfg.nesterov, "staleness_power": self.cfg.staleness_power},
            "max_tokens": self.cfg.max_tokens, "stop": False, "done": False,
            "hparams": self.hparams, "created_at": now, "workers": {}, "history": [],
        }
        self._worker_entry(st, now)
        self.store.commit(st, rev, files=files, message=f"create swarm from {self.name}")
        self.base, self.base_version = theta, 0
        return JoinInfo(0, 0, True, False)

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
                new_theta, new_mom = outer_step(theta, mom, delta, weight, o["lr"], o["momentum"], o["nesterov"])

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
