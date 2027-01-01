"""Paid and own-hardware backends: RunPod, Vast.ai, Modal, SkyPilot (20+ clouds) and SSH.

They follow the same contract as the free-tier backends in ``compute.py``
(avail / option / acquire) and the same rules:

* every machine gets a provider-side cap where one exists (RunPod ``stopAt`` and
  terminate-on-exit, Modal ``timeout``, SkyPilot ``--down``/autostop, Vast.ai
  self-destroy), a local watchdog, and a ``finally`` that deletes it;
* secrets travel as provider secrets/env vars or inside the base64 bootstrap,
  and are redacted from every log line;
* paid backends are only planned with ``--allow-paid --budget-usd N``.

SkyPilot is the wide net: one backend reaches AWS, GCP, Azure, OCI, Lambda,
Nebius, RunPod, Vast, Fluidstack, Cudo, Paperspace, Shadeform, Prime Intellect,
Verda, Seeweb, IBM, SCP, vSphere, Kubernetes and Slurm, with whatever
credentials ``sky check`` finds. Anything else on the internet joins through
``gpu-swarm agent --pool`` (see ``pool.py``).
"""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from .compute import (
    CANCEL,
    DEFAULT_SRC,
    Backend,
    GpuOption,
    Status,
    _redact,
    _run,
    _secret_env,
    _short,
    _train_src,
    bootstrap_script,
)

# Runs the base64 bootstrap inside any Linux container that has python3.
REMOTE_SH = ("command -v git >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq git) "
             ">/dev/null 2>&1; echo \"$GPU_SWARM_SCRIPT_B64\" | base64 -d > /tmp/gswarm.py && "
             "python3 -u /tmp/gswarm.py")
DEFAULT_IMAGE = os.environ.get("GPU_SWARM_IMAGE", "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime")


def _b64(s: str) -> str:
    return base64.b64encode(s.encode()).decode()


def stream_cancellable(cmd: list[str], log, prefix: str, timeout: float, redact: list[str],
                       env: dict | None = None, stdin: str | None = None, on_cancel=None) -> int:
    """Like compute._stream, but also stops (SIGINT, then SIGKILL) when CANCEL is set."""
    shown = " ".join(_redact(shlex.quote(c), redact) for c in cmd)
    log(f"{prefix} + {shown[:400]}")
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                             env={**os.environ, **(env or {})}, start_new_session=True)
    except FileNotFoundError:
        log(f"{prefix} {cmd[0]}: not installed")
        return 127
    if stdin is not None:
        try:
            p.stdin.write(stdin)
            p.stdin.close()
        except OSError:
            pass
    end = time.time() + timeout

    def watchdog():
        while p.poll() is None:
            if CANCEL.is_set() or time.time() > end:
                why = "cancelled" if CANCEL.is_set() else f"hit max runtime {timeout / 3600:.2f} h"
                log(f"{prefix} {why}; stopping")
                if on_cancel:
                    try:
                        on_cancel()
                    except Exception as e:  # noqa: BLE001
                        log(f"{prefix} cleanup error: {e}")
                try:
                    os.killpg(p.pid, signal.SIGINT)
                    p.wait(30)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except OSError:
                        pass
                return
            time.sleep(1)

    threading.Thread(target=watchdog, daemon=True).start()
    for line in p.stdout:
        log(f"{prefix} {_redact(line.rstrip(), redact)}")
    rc = p.wait()
    return 130 if CANCEL.is_set() and rc != 0 else rc


# ---------------------------------------------------------------- RunPod (REST API v2)

RUNPOD_API = os.environ.get("RUNPOD_API_URL", "https://api.runpod.io/v2")
# Rough community-cloud $/h, used only when the live catalog can't be read.
RUNPOD_GPUS = {
    "NVIDIA H100 80GB HBM3": (2.69, "H100 80GB"),
    "NVIDIA A100-SXM4-80GB": (1.39, "A100 80GB"),
    "NVIDIA L40S": (0.79, "L40S"),
    "NVIDIA RTX A6000": (0.49, "RTX A6000"),
    "NVIDIA GeForce RTX 4090": (0.34, "RTX 4090"),
    "NVIDIA GeForce RTX 3090": (0.22, "RTX 3090"),
    "NVIDIA RTX A5000": (0.16, "RTX A5000"),
}


class RunPod(Backend):
    """On-demand pods through the RunPod REST API v2. Needs RUNPOD_API_KEY."""

    name = "runpod"
    paid = True
    accelerators = ["NVIDIA GeForce RTX 4090", "NVIDIA RTX A6000", "NVIDIA L40S", "NVIDIA A100-SXM4-80GB",
                    "NVIDIA H100 80GB HBM3", "NVIDIA GeForce RTX 3090"]

    def __init__(self):
        self._catalog: dict[str, dict] | None = None

    def _key(self) -> str | None:
        from .secrets import load_secrets

        load_secrets(("RUNPOD_API_KEY",))
        return os.environ.get("RUNPOD_API_KEY")

    def _http(self, method: str, path: str, body: dict | None = None, timeout: float = 60):
        if not RUNPOD_API.startswith("https://"):  # the bearer token must never go to file:// or plain http
            return 0, {"error": f"refusing non-https RUNPOD_API_URL {RUNPOD_API!r}"}
        req = urllib.request.Request(  # noqa: S310 - scheme checked aboveRUNPOD_API + path, method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": f"Bearer {self._key()}",
                                              "Content-Type": "application/json", "User-Agent": "gpu-swarm"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {"error": str(e)}
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return 0, {"error": str(e)}

    def catalog(self) -> dict[str, dict]:
        if self._catalog is None:
            code, body = self._http("GET", "/catalog/gpus", timeout=30)
            self._catalog = {g["id"]: g for g in body.get("gpus", [])} if code == 200 else {}
        return self._catalog

    def avail(self, probe=False):
        if not self._key():
            return Status("runpod", False, note="set RUNPOD_API_KEY (runpod.io > Settings > API Keys)")
        code, body = self._http("GET", "/pods", timeout=30)
        if code in (401, 403):
            return Status("runpod", False, note=f"API key rejected ({code})")
        if code != 200:
            return Status("runpod", False, note=f"API unreachable: {_short(str(body))}")
        cat = self.catalog()
        good = [g for g in cat.values() if g.get("availability") in ("HIGH", "MEDIUM")]
        gpus = [f"{g.get('name', g['id'])} ${(g.get('price') or {}).get('community') or '?'}/h" for g in good[:6]]
        running = body if isinstance(body, list) else body.get("pods", [])
        return Status("runpod", True, "pay as you go (prepaid balance)", "unknown",
                      f"{len(running)} pod(s) already in the account; per-second billing", gpus)

    def option(self, accelerator, status=None):
        g = self.catalog().get(accelerator) if self._key() else None
        base, label = RUNPOD_GPUS.get(accelerator, (1.0, accelerator.replace("NVIDIA ", "")))
        price = base
        if g:
            p = g.get("price") or {}
            price = float(p.get("community") or p.get("secure") or base)
            label = g.get("name", label)
        count = 1
        return GpuOption("runpod", accelerator, gpus=count, label=label, usd_per_hour=price * count, paid=True,
                         note="community cloud, terminates on exit")

    def pod_body(self, name: str, gpu: str, count: int, env: dict, max_hours: float) -> dict:
        stop_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + max_hours * 3600 + 300))
        return {
            "name": name, "image": os.environ.get("GPU_SWARM_RUNPOD_IMAGE", DEFAULT_IMAGE),
            "gpu": {"id": gpu, "count": count}, "cloud": os.environ.get("GPU_SWARM_RUNPOD_CLOUD", "COMMUNITY"),
            "disk": int(os.environ.get("GPU_SWARM_DISK_GB", "40")), "env": env,
            "cmd": ["bash", "-lc", REMOTE_SH], "stopAt": stop_at,
            "restarts": {"policy": "NEVER", "terminateOnExit": True},
        }

    def acquire(self, args, max_hours, accelerators, log, src=DEFAULT_SRC, dry_run=False, slot=None, extra_env=None):
        if not self._key() and not dry_run:
            log("[runpod] RUNPOD_API_KEY is not set")
            return 1
        secrets = _secret_env()
        script = bootstrap_script(args, max_hours, src, extra_env={"GPU_SWARM_BACKEND": "runpod", **(extra_env or {})})
        env = {**secrets, "GPU_SWARM_SCRIPT_B64": _b64(script)}
        red = list(secrets.values()) + [env["GPU_SWARM_SCRIPT_B64"], self._key() or ""]
        for spec in accelerators or self.accelerators:
            if CANCEL.is_set():
                return 130
            gpu, _, n = spec.partition(":")
            name = f"gpu-swarm-{slot or 0}-{uuid.uuid4().hex[:6]}"
            body = self.pod_body(name, gpu, int(n or 1), env, max_hours)
            if dry_run:
                shown = {**body, "env": {k: "***" for k in body["env"]}}
                log(f"[runpod] would POST /pods {json.dumps(shown)[:300]}")
                return 0
            code, pod = self._http("POST", "/pods", body)
            if code not in (200, 201) or not pod.get("id"):
                log(f"[runpod] {gpu} x{n or 1}: could not create pod ({code}): {_short(_redact(str(pod), red), 240)}")
                continue
            pid = pod["id"]
            log(f"[runpod] pod {pid} ({gpu} x{n or 1}, ${pod.get('cost', '?')}/h) created; max {max_hours} h")
            try:
                return self._wait(pid, max_hours, log)
            finally:
                self._http("DELETE", f"/pods/{pid}")
                log(f"[runpod] pod {pid} deleted")
        return 1

    def _wait(self, pid, max_hours, log):
        end = time.time() + max_hours * 3600 + 600
        last = ""
        while time.time() < end:
            if CANCEL.is_set():
                return 130
            code, pod = self._http("GET", f"/pods/{pid}", timeout=30)
            st = (pod.get("status") or ("TERMINATED" if code == 404 else "?")) if isinstance(pod, dict) else "?"
            if st != last:
                log(f"[runpod] {pid}: {st}")
                last = st
            if st in ("EXITED", "TERMINATED"):
                return 0
            if st == "ERROR":
                return 1
            time.sleep(20)
        log(f"[runpod] {pid} hit max runtime")
        return 1


# ---------------------------------------------------------------- Vast.ai (marketplace CLI)

class VastAI(Backend):
    """Cheapest-first rentals from the Vast.ai marketplace via the ``vastai`` CLI."""

    name = "vast"
    paid = True
    accelerators = ["RTX_4090", "RTX_3090", "RTX_A6000", "L40S", "A100_SXM4", "H100_SXM", "RTX_5090"]
    QUERY = "num_gpus={n} gpu_name={gpu} rentable=true verified=true reliability>0.98 cuda_max_good>=12.1 inet_down>=200 disk_space>=40"

    def __init__(self):
        self._offers: dict[str, list[dict]] = {}

    def _cli(self):
        venv_cli = os.path.join(os.path.dirname(sys.executable), "vastai")
        return venv_cli if os.path.exists(venv_cli) else shutil.which("vastai")

    def _has_key(self) -> bool:
        from .secrets import load_secrets

        load_secrets(("VAST_API_KEY",))
        return bool(os.environ.get("VAST_API_KEY")) or any(
            Path(p).expanduser().exists() for p in ("~/.config/vastai/vast_api_key", "~/.vast_api_key"))

    def _cmd(self, *args):
        cmd = [self._cli(), *args]
        if os.environ.get("VAST_API_KEY"):
            cmd += ["--api-key", os.environ["VAST_API_KEY"]]
        return cmd

    def offers(self, gpu: str, n: int = 1) -> list[dict]:
        key = f"{gpu}:{n}"
        if key not in self._offers:
            rc, out = _run(self._cmd("search", "offers", self.QUERY.format(n=n, gpu=gpu), "-o", "dph_total", "--raw"),
                           timeout=60)
            try:
                self._offers[key] = json.loads(out) if rc == 0 else []
            except ValueError:
                self._offers[key] = []
        return self._offers[key]

    def avail(self, probe=False):
        if not self._cli():
            return Status("vast", False, note="vastai CLI not installed (pip install vastai)")
        if not self._has_key():
            return Status("vast", False, note="run vastai set api-key KEY (cloud.vast.ai/manage-keys)")
        rc, out = _run(self._cmd("show", "user", "--raw"), timeout=30)
        if rc != 0:
            return Status("vast", False, note="API key rejected: " + _short(out))
        try:
            credit = float(json.loads(out).get("credit", 0))
        except (ValueError, AttributeError):
            credit = None
        cheapest = []
        for g in self.accelerators[:3]:
            o = self.offers(g)
            if o:
                cheapest.append(f"{g} ${o[0].get('dph_total', 0):.2f}/h")
        can = "no" if credit is not None and credit <= 0.5 else ("yes" if cheapest else "unknown")
        return Status("vast", True, f"${credit:.2f} credit" if credit is not None else "prepaid credit", can,
                      "marketplace: verified hosts, reliability>0.98, cheapest first", cheapest)

    def option(self, accelerator, status=None):
        gpu, _, n = accelerator.partition(":")
        n = int(n or 1)
        o = self.offers(gpu, n) if (self._cli() and self._has_key()) else []
        price = float(o[0]["dph_total"]) if o else {"RTX_4090": 0.35, "RTX_3090": 0.2, "H100_SXM": 2.0,
                                                     "A100_SXM4": 1.0}.get(gpu, 0.8) * n
        return GpuOption("vast", accelerator, gpus=n, label=f"{n}x{gpu}" if n > 1 else gpu, usd_per_hour=price,
                         paid=True, note=f"{len(o)} offers" if o else "no live offers read")

    def onstart(self, script_b64: str) -> str:
        # Destroy the instance from inside once the worker exits (CONTAINER_ID/CONTAINER_API_KEY are set by Vast).
        return (f"export GPU_SWARM_SCRIPT_B64={script_b64}; ({REMOTE_SH}) 2>&1 | tee /tmp/gswarm.log; "
                "pip install -q vastai >/dev/null 2>&1; "
                "vastai destroy instance \"$CONTAINER_ID\" --api-key \"$CONTAINER_API_KEY\" || true")

    def acquire(self, args, max_hours, accelerators, log, src=DEFAULT_SRC, dry_run=False, slot=None, extra_env=None):
        if not self._cli() and not dry_run:
            log("[vast] vastai CLI not installed")
            return 1
        secrets = _secret_env()
        script = bootstrap_script(args, max_hours, src, secrets=secrets,
                                  extra_env={"GPU_SWARM_BACKEND": "vast", **(extra_env or {})})
        b64 = _b64(script)
        onstart = self.onstart(b64)
        if len(onstart) > 15000:
            log("[vast] bootstrap too large for --onstart-cmd (16 KB limit)")
            return 1
        red = list(secrets.values()) + [b64, os.environ.get("VAST_API_KEY", "")]
        for spec in accelerators or self.accelerators:
            if CANCEL.is_set():
                return 130
            gpu, _, n = spec.partition(":")
            if dry_run:
                log(f"[vast] would rent the cheapest {n or 1}x{gpu} offer and run the bootstrap (self-destroys)")
                return 0
            offers = self.offers(gpu, int(n or 1))
            if not offers:
                log(f"[vast] no {gpu} offers match")
                continue
            for off in offers[:3]:  # cheapest few; hosts sometimes refuse
                rc, out = _run(self._cmd("create", "instance", str(off["id"]), "--image", DEFAULT_IMAGE,
                                         "--disk", os.environ.get("GPU_SWARM_DISK_GB", "40"),
                                         "--onstart-cmd", onstart, "--raw"), timeout=120)
                m = re.search(r'"new_contract"\s*:\s*(\d+)', out)
                if rc != 0 or not m:
                    log(f"[vast] offer {off['id']} refused: {_short(_redact(out, red))}")
                    continue
                iid = m.group(1)
                log(f"[vast] instance {iid} ({gpu}, ${off.get('dph_total', 0):.2f}/h, "
                    f"{off.get('geolocation', '?')}); max {max_hours} h")
                try:
                    return self._wait(iid, max_hours, log)
                finally:
                    _run(self._cmd("destroy", "instance", iid), timeout=60)
                    log(f"[vast] instance {iid} destroyed")
        return 1

    def _wait(self, iid, max_hours, log):
        end = time.time() + max_hours * 3600 + 600
        booted, last = False, ""
        boot_deadline = time.time() + 20 * 60
        while time.time() < end:
            if CANCEL.is_set():
                return 130
            rc, out = _run(self._cmd("show", "instance", iid, "--raw"), timeout=60)
            try:
                info = json.loads(out) if rc == 0 else {}
            except ValueError:
                info = {}
            if rc != 0 and ("not found" in out.lower() or "no instance" in out.lower()):
                return 0 if booted else 1  # destroyed itself after the worker finished
            st = str(info.get("actual_status") or info.get("cur_state") or "?")
            if st != last:
                log(f"[vast] {iid}: {st}")
                last = st
            booted = booted or st == "running"
            if st in ("exited", "offline", "unknown") and booted:
                return 0 if st == "exited" else 1
            if not booted and time.time() > boot_deadline:
                log(f"[vast] {iid} never reached running")
                return 1
            time.sleep(20)
        return 1


# ---------------------------------------------------------------- Modal (serverless, $30/month included)

# Base $/h from modal.com/pricing (per-second billing).
MODAL_GPUS = {"B200": 7.49, "H200": 4.99, "H100": 4.29, "RTX-PRO-6000": 3.39, "A100-80GB": 2.69,
              "A100-40GB": 2.19, "L40S": 1.99, "A10": 0.99, "L4": 0.74, "T4": 0.54}

MODAL_APP = '''\
# Generated by gpu-swarm. Secrets are read from the local environment at launch, never written here.
import base64, os, subprocess, sys
import modal

GPU = {gpu!r}
NAMES = {names!r}
app = modal.App({app!r})
image = modal.Image.debian_slim(python_version="3.11").apt_install("git").pip_install({pip!r})


@app.function(gpu=GPU, timeout={timeout}, image=image,
              secrets=[modal.Secret.from_dict({{k: os.environ[k] for k in NAMES if os.environ.get(k)}})])
def run(script_b64: str) -> int:
    open("/tmp/gswarm.py", "wb").write(base64.b64decode(script_b64))
    return subprocess.call([sys.executable, "-u", "/tmp/gswarm.py"])


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote(os.environ["GPU_SWARM_SCRIPT_B64"]))
'''


class Modal(Backend):
    name = "modal"
    paid = True
    accelerators = ["H100", "A100-80GB", "L40S", "A10", "L4", "T4"]

    def _cli(self):
        venv_cli = os.path.join(os.path.dirname(sys.executable), "modal")
        return venv_cli if os.path.exists(venv_cli) else shutil.which("modal")

    def avail(self, probe=False):
        if not self._cli():
            return Status("modal", False, note="modal not installed (pip install modal && modal setup)")
        signed = bool(os.environ.get("MODAL_TOKEN_ID")) or Path("~/.modal.toml").expanduser().exists()
        if not signed:
            return Status("modal", False, note="run modal setup")
        rc, out = _run([self._cli(), "profile", "current"], timeout=30)
        return Status("modal", rc == 0, "Starter: $30/month compute included, then per second", "unknown",
                      f"workspace {out.strip() or '?'}; up to 8 GPUs per container, 24 h max per call",
                      list(self.accelerators))

    def option(self, accelerator, status=None):
        gpu, _, n = accelerator.partition(":")
        n = int(n or 1)
        return GpuOption("modal", accelerator, gpus=n, label=f"{n}x{gpu}" if n > 1 else gpu,
                         usd_per_hour=MODAL_GPUS.get(gpu, 3.0) * n, paid=True,
                         note="$30/month included on Starter")

    def app_source(self, gpu: str, max_hours: float, src: str) -> str:
        return MODAL_APP.format(gpu=gpu, names=list(_secret_env()), app=f"gpu-swarm-{uuid.uuid4().hex[:6]}",
                                pip=_train_src(src), timeout=int(min(86400, max(300, max_hours * 3600))))

    def acquire(self, args, max_hours, accelerators, log, src=DEFAULT_SRC, dry_run=False, slot=None, extra_env=None):
        if not self._cli() and not dry_run:
            log("[modal] modal CLI not installed")
            return 1
        secrets = _secret_env()
        script = bootstrap_script(args, max_hours, src, extra_env={"GPU_SWARM_SKIP_INSTALL": "1",
                                                                   "GPU_SWARM_BACKEND": "modal", **(extra_env or {})})
        accs = accelerators or self.accelerators
        # Modal takes a fallback list itself, so one call covers every accelerator.
        gpu = accs if len(accs) > 1 else accs[0]
        app = self.app_source(gpu, max_hours, src)
        if dry_run:
            log(f"[modal] would: modal run <app> with gpu={gpu}, timeout {min(24, max_hours)} h")
            return 0
        path = Path(tempfile.mkdtemp(prefix="gpu-swarm-modal-")) / "gswarm_app.py"
        path.write_text(app)
        b64 = _b64(script)
        return stream_cancellable([self._cli(), "run", str(path)], log, "[modal]", max_hours * 3600 + 900,
                                  list(secrets.values()) + [b64], env={"GPU_SWARM_SCRIPT_B64": b64})


# ---------------------------------------------------------------- SkyPilot (AWS, GCP, Azure, Lambda, k8s, Slurm ...)

# Fallback on-demand $/h when `sky gpus list` can't be read (cheapest cloud, order of magnitude).
SKY_GPUS = {"H100": 2.5, "A100-80GB": 1.8, "A100": 1.3, "L40S": 1.0, "A10G": 1.0, "L4": 0.7, "T4": 0.35,
            "V100": 0.9, "A10": 0.75, "RTX4090": 0.4, "H200": 3.5, "B200": 5.0}


class SkyPilot(Backend):
    """Any cloud SkyPilot can reach. Accelerator spec: ``[infra/]GPU[:count][@spot]``.

    Examples: ``A100:8``  ``aws/H100:8@spot``  ``gcp/us-central1/L4``  ``k8s/my-ctx/A100``  ``lambda/H100``.
    """

    name = "skypilot"
    paid = True
    accelerators = ["H100:1", "A100-80GB:1", "A100:1", "L40S:1", "A10G:1", "L4:1", "T4:1"]

    def __init__(self):
        self._prices: dict[str, float] = {}
        self._enabled: list[str] | None = None

    def _cli(self):
        venv_cli = os.path.join(os.path.dirname(sys.executable), "sky")
        return venv_cli if os.path.exists(venv_cli) else shutil.which("sky")

    @staticmethod
    def parse(spec: str) -> dict:
        spot = spec.endswith("@spot")
        spec = spec.removesuffix("@spot")
        infra, _, acc = spec.rpartition("/")
        gpu, _, n = acc.partition(":")
        return {"infra": infra or None, "gpu": gpu, "count": int(float(n)) if n else 1, "spot": spot}

    def enabled(self) -> list[str]:
        if self._enabled is None:
            rc, out = _run([self._cli(), "check", "-o", "json"], timeout=180)
            clouds = self.parse_check(out)
            if not clouds:
                rc, out = _run([self._cli(), "check"], timeout=180)
                clouds = self.parse_check(out)
            self._enabled = clouds
        return self._enabled

    @staticmethod
    def parse_check(out: str) -> list[str]:
        """Enabled infra names from `sky check` (JSON if it parses, else the table)."""
        found: set[str] = set()

        def walk(x, key=None):
            if isinstance(x, dict):
                if key and (x.get("enabled") is True or str(x.get("status", "")).lower() == "enabled"):
                    found.add(str(x.get("name") or key))
                for k, v in x.items():
                    if k in ("enabled_clouds", "enabled_infra") and isinstance(v, list):
                        found.update(str(i) for i in v)
                    elif isinstance(v, str) and v.lower() == "enabled":
                        found.add(k)
                    else:
                        walk(v, k)
            elif isinstance(x, list):
                for v in x:
                    walk(v, key)

        if "{" in out:
            try:
                walk(json.loads(out[out.index("{"):]))
            except ValueError:
                pass
        if not found:
            found.update(m.strip() for m in re.findall(r"^\s*([A-Za-z][\w .()-]*?):\s*enabled", out, re.M))
        return sorted(f for f in found if f)

    def price(self, gpu: str, count: int, spot: bool) -> float:
        key = f"{gpu}:{count}:{spot}"
        if key not in self._prices:
            p = None
            if self._cli():
                rc, out = _run([self._cli(), "gpus", "list", f"{gpu}:{count}", "-o", "json"], timeout=90)
                field_ = "spot_price" if spot else "price"
                vals = [float(v) for v in re.findall(rf'"{field_}"\s*:\s*([0-9.]+)', out) if float(v) > 0]
                p = min(vals) if vals else None
            self._prices[key] = p if p is not None else SKY_GPUS.get(gpu, 2.0) * count * (0.4 if spot else 1)
        return self._prices[key]

    def avail(self, probe=False):
        if not self._cli():
            return Status("skypilot", False, note='not installed: pip install "skypilot[aws,gcp,azure,lambda,runpod,'
                          'kubernetes]" (pick your clouds), then sky check')
        clouds = self.enabled()
        if not clouds:
            return Status("skypilot", False, note="sky check found no cloud credentials")
        return Status("skypilot", True, "your cloud accounts (on-demand or spot)", "unknown",
                      f"enabled: {', '.join(clouds)}; clusters auto-down after the job", clouds)

    def option(self, accelerator, status=None):
        s = self.parse(accelerator)
        where = f"{s['infra']}/" if s["infra"] else ""
        return GpuOption("skypilot", accelerator, gpus=s["count"],
                         label=f"{where}{s['count']}x{s['gpu']}{' spot' if s['spot'] else ''}",
                         usd_per_hour=self.price(s["gpu"], s["count"], s["spot"]), paid=True,
                         note="cheapest enabled cloud" if not s["infra"] else "")

    def launch_cmd(self, cluster: str, spec: str, max_hours: float, b64: str, secret_names: list[str]) -> list[str]:
        s = self.parse(spec)
        cmd = [self._cli() or "sky", "launch", "-c", cluster, "--gpus", f"{s['gpu']}:{s['count']}",
               "--down", "-i", "10", "-y", "--env", f"GPU_SWARM_SCRIPT_B64={b64}"]
        if s["infra"]:
            cmd += ["--infra", s["infra"]]
        if s["spot"]:
            cmd += ["--use-spot"]
        for k in secret_names:
            cmd += ["--secret", k]  # value taken from our environment, kept off the command line
        return cmd + [f"timeout {int(max_hours * 3600)} bash -c {shlex.quote(REMOTE_SH)}"]

    def acquire(self, args, max_hours, accelerators, log, src=DEFAULT_SRC, dry_run=False, slot=None, extra_env=None):
        if not self._cli() and not dry_run:
            log("[skypilot] sky not installed")
            return 1
        secrets = _secret_env()
        script = bootstrap_script(args, max_hours, src, extra_env={"GPU_SWARM_BACKEND": "skypilot", **(extra_env or {})})
        b64 = _b64(script)
        for spec in accelerators or self.accelerators:
            if CANCEL.is_set():
                return 130
            cluster = f"gswarm-{slot or 0}-{uuid.uuid4().hex[:5]}"
            cmd = self.launch_cmd(cluster, spec, max_hours, b64, list(secrets))
            if dry_run:
                log(f"[skypilot] would: {shlex.join(cmd[:-1])} '<bootstrap>'".replace(b64, "<b64>"))
                return 0
            try:
                rc = stream_cancellable(cmd, log, f"[skypilot:{cluster}]", max_hours * 3600 + 1800,
                                        list(secrets.values()) + [b64])
            finally:
                _run([self._cli(), "down", "-y", cluster], timeout=900)
                log(f"[skypilot] cluster {cluster} torn down")
            if rc == 0:
                return 0
            if rc == 130:
                return rc
            log(f"[skypilot] {spec} failed (rc={rc}); trying the next accelerator")
        return 1


# ---------------------------------------------------------------- SSH (your own machines)

def ssh_hosts() -> list[dict]:
    """Hosts from $GPU_SWARM_SSH_HOSTS (comma list) or ~/.config/gpu-swarm/hosts.

    One host per line: ``user@host [gpus=N] [python=/path/python3] [usd=0.0] # comment``.
    """
    lines = [h for h in os.environ.get("GPU_SWARM_SSH_HOSTS", "").split(",") if h.strip()]
    path = Path(os.environ.get("GPU_SWARM_HOSTS_FILE", "~/.config/gpu-swarm/hosts")).expanduser()
    if not lines and path.exists():
        lines = path.read_text().splitlines()
    out = []
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        host, *kv = line.split()
        d = {"host": host, "gpus": 1, "python": "python3", "usd": 0.0}
        for item in kv:
            k, _, v = item.partition("=")
            d[k] = int(v) if k == "gpus" else float(v) if k == "usd" else v
        out.append(d)
    return out


class SSH(Backend):
    """Any machine you can ``ssh`` into: workstations, lab servers, a friend's PC, a reserved cloud VM."""

    name = "ssh"

    @property
    def accelerators(self):  # type: ignore[override]
        return [h["host"] for h in ssh_hosts()]

    def avail(self, probe=False):
        hosts = ssh_hosts()
        if not hosts:
            return Status("ssh", False, note="no hosts: set GPU_SWARM_SSH_HOSTS=user@a,user@b or write "
                          "~/.config/gpu-swarm/hosts (one per line)")
        gpus, can = [], "unknown"
        if probe:
            ok = 0
            for h in hosts:
                rc, out = _run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", h["host"],
                                "nvidia-smi --query-gpu=name --format=csv,noheader"], timeout=30)
                if rc == 0:
                    ok += 1
                    gpus += [f"{h['host']}: {g.strip()}" for g in out.splitlines() if g.strip()]
            can = "yes" if ok else "no"
        return Status("ssh", True, f"{len(hosts)} host(s), your hardware", can,
                      "runs over ssh (BatchMode, key auth); remote `timeout` caps the runtime",
                      gpus or [h["host"] for h in hosts])

    def option(self, accelerator, status=None):
        h = next((x for x in ssh_hosts() if x["host"] == accelerator), {"gpus": 1, "usd": 0.0})
        return GpuOption("ssh", accelerator, gpus=int(h["gpus"]), label=accelerator, usd_per_hour=float(h["usd"]))

    def default_slots(self, status=None):
        return max(1, len(ssh_hosts()))

    def acquire(self, args, max_hours, accelerators, log, src=DEFAULT_SRC, dry_run=False, slot=None, extra_env=None):
        hosts = accelerators or self.accelerators
        if not hosts:
            log("[ssh] no hosts configured")
            return 1
        host = hosts[(slot or 0) % len(hosts)]
        h = next((x for x in ssh_hosts() if x["host"] == host), {"python": "python3"})
        secrets = _secret_env()
        script = bootstrap_script(args, max_hours, src, secrets=secrets,
                                  extra_env={"GPU_SWARM_BACKEND": "ssh", **(extra_env or {})})
        remote = f"timeout {int(max_hours * 3600)} {h.get('python', 'python3')} -u -"
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=60", host, remote]
        if dry_run:
            log(f"[ssh:{host}] would: {shlex.join(cmd)} < bootstrap")
            return 0
        # The script (with secrets) goes over stdin, so it never appears in a process list.
        return stream_cancellable(cmd, log, f"[ssh:{host}]", max_hours * 3600 + 300, list(secrets.values()),
                                  stdin=script)


def _register():
    from .compute import register

    register(SSH(), before="kaggle")
    for b in (VastAI(), RunPod(), Modal(), SkyPilot()):
        register(b, before="hf_zerogpu")


_register()
