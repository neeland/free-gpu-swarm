"""Detect which free-GPU platform we're running on and what it allows."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

HOUR = 3600.0


@dataclass(frozen=True)
class PlatformSpec:
    name: str
    max_session_s: float | None  # hard cap the provider enforces
    default_budget_s: float | None  # how long we plan to run before a clean exit
    can_train: bool
    secrets_hint: str


SPECS: dict[str, PlatformSpec] = {
    "kaggle": PlatformSpec("kaggle", 12 * HOUR, 11.5 * HOUR, True,
                           "Add-ons > Secrets: add HF_TOKEN and WANDB_API_KEY, tick 'attach' for this notebook"),
    "colab": PlatformSpec("colab", 12 * HOUR, 11.5 * HOUR, True,
                          "Key icon in left sidebar: add HF_TOKEN and WANDB_API_KEY, enable notebook access"),
    "lightning": PlatformSpec("lightning", None, 3 * HOUR, True,
                              "Teamspace settings > Secrets: HF_TOKEN and WANDB_API_KEY become env vars"),
    "paperspace": PlatformSpec("paperspace", 6 * HOUR, 5.5 * HOUR, True,
                               "Project > Secrets, or set env vars in the first notebook cell"),
    "hf_space": PlatformSpec("hf_space", None, None, False,
                             "Space settings > Variables and secrets: HF_TOKEN"),
    "runpod": PlatformSpec("runpod", None, None, True, "pod env vars (gpu-swarm acquire sets them) or RunPod secrets"),
    "vast": PlatformSpec("vast", None, None, True, "instance env (-e) or Account > Environment Variables"),
    "modal": PlatformSpec("modal", 24 * HOUR, 23.5 * HOUR, True, "modal.Secret (gpu-swarm acquire creates one)"),
    "skypilot": PlatformSpec("skypilot", None, None, True, "sky launch --secret HF_TOKEN --secret WANDB_API_KEY"),
    "studiolab": PlatformSpec("studiolab", 4 * HOUR, 3.5 * HOUR, True, "export in the terminal, or a .env file"),
    "local": PlatformSpec("local", None, None, True, "export HF_TOKEN=... WANDB_API_KEY=..."),
}


def detect(env: dict[str, str] | None = None) -> str:
    env = dict(os.environ) if env is None else env
    if "KAGGLE_KERNEL_RUN_TYPE" in env or "KAGGLE_URL_BASE" in env:
        return "kaggle"
    if "COLAB_RELEASE_TAG" in env or "COLAB_GPU" in env or (env is os.environ and "google.colab" in sys.modules):
        return "colab"
    if any(k.startswith(("LIGHTNING_CLOUD", "LIGHTNING_CLOUDSPACE")) for k in env):
        return "lightning"
    if "RUNPOD_POD_ID" in env:
        return "runpod"
    if "VAST_CONTAINERLABEL" in env or ("CONTAINER_API_KEY" in env and "CONTAINER_ID" in env):
        return "vast"
    if "MODAL_TASK_ID" in env or "MODAL_ENVIRONMENT" in env:
        return "modal"
    if any(k.startswith("SKYPILOT_") for k in env):
        return "skypilot"
    if "SPACE_ID" in env:
        return "hf_space"
    if "SAGEMAKER_INTERNAL_IMAGE_URI" in env or env.get("HOME", "").startswith("/home/studio-lab-user"):
        return "studiolab"
    if any(k.startswith(("PAPERSPACE_", "GRADIENT_")) for k in env):
        return "paperspace"
    return "local"


def spec(name: str | None = None) -> PlatformSpec:
    return SPECS[name or detect()]


def gpu_summary() -> dict:
    """Best-effort GPU description: count, names, memory, compute capability."""
    try:
        import torch

        if torch.cuda.is_available():
            devs = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
            return {
                "count": len(devs),
                "names": [d.name for d in devs],
                "mem_gb": [round(d.total_memory / 2**30, 1) for d in devs],
                "capability": [f"{d.major}.{d.minor}" for d in devs],
            }
    except ImportError:
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip().splitlines()
            return {"count": len(out), "names": [line.split(",")[0].strip() for line in out]}
        except (OSError, subprocess.SubprocessError):
            pass
    return {"count": 0, "names": []}


def gpu_label() -> str:
    g = gpu_summary()
    if not g["count"]:
        return "cpu"
    name = g["names"][0].replace("NVIDIA ", "").replace("Tesla ", "")
    return f"{g['count']}x{name}" if g["count"] > 1 else name
