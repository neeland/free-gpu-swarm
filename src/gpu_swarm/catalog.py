"""Every GPU source gpu-swarm knows about, and how each one joins the system.

``route`` says how gpu-swarm reaches it:

* ``native:<backend>``  gpu-swarm starts and stops it itself (``acquire``, ``fleet``, ``pool up``)
* ``skypilot:<infra>``  started through the SkyPilot backend with your own cloud account
* ``agent``             you open it (notebook, console, VM) and paste ``gpu-swarm pool join`` output

Quotas and prices move often. ``verified`` is the date someone last checked an
entry against the provider's own page (``None`` = not yet checked); treat the
rest as a starting point and read the provider's page and terms before use.

The same data is published as ``data/gpu-sources.json`` (schema:
``data/gpu-sources.schema.json``, CC0). Regenerate it after editing this file::

    python -m gpu_swarm.catalog --write
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA_VERSION = 1
KINDS = ("free", "credits", "marketplace", "cloud", "own")


@dataclass(frozen=True)
class Source:
    name: str
    kind: str          # free | credits | marketplace | cloud | own
    gpus: str
    free: str
    route: str
    url: str
    notes: str = ""
    verified: str | None = None  # YYYY-MM-DD the entry was last checked against the provider's page

    @property
    def id(self) -> str:
        return re.sub(r"[^a-z0-9]+", "-", self.name.lower().split(" (")[0]).strip("-")


SOURCES: list[Source] = [
    # --- free tiers
    Source("Kaggle", "free", "2x T4 16GB, P100, TPU v5e-8", "~30 GPU-h/week", "native:kaggle",
           "https://www.kaggle.com/code", "phone-verified account; 12 h sessions"),
    Source("Google Colab", "free", "T4 (free); L4/A100/H100 on compute units", "dynamic", "native:colab",
           "https://colab.research.google.com", "needs the colab CLI for headless use"),
    Source("Lightning AI", "free", "T4, L4, A10G, L40S, A100, H100", "monthly free credits", "native:lightning",
           "https://lightning.ai", "Studios sleep when idle"),
    Source("Hugging Face ZeroGPU", "free", "H200 / RTX PRO 6000 slices", "minutes/day", "native:hf_zerogpu",
           "https://huggingface.co/docs/hub/spaces-zerogpu", "inference/eval only"),
    Source("Paperspace Gradient", "free", "M4000 (free); paid A100/H100", "free notebooks, often full", "agent",
           "https://www.paperspace.com/gradient", "also reachable as skypilot:paperspace (paid VMs)"),
    Source("SageMaker Studio Lab", "free", "T4", "a few GPU-h/day", "agent",
           "https://studiolab.sagemaker.aws", "no API: open a terminal and paste the join line"),
    Source("Google TPU Research Cloud", "free", "TPU v4/v5e pods", "by application", "skypilot:gcp",
           "https://sites.research.google/trc/", "research credits for GCP TPUs"),
    # --- monthly credits
    Source("Modal", "credits", "T4 ... H100, H200, B200 (up to 8/container)", "$30/month on Starter",
           "native:modal", "https://modal.com/pricing", "per-second billing, 24 h per call", "2027-01-01"),
    Source("Hugging Face Jobs", "credits", "T4 ... 8x H200", "prepaid credits", "native:hf_jobs",
           "https://huggingface.co/docs/huggingface_hub/guides/jobs", "per-minute billing"),
    # --- GPU marketplaces and neoclouds
    Source("RunPod", "marketplace", "RTX 3090/4090/5090, A6000, L40S, A100, H100, H200, B200", "-",
           "native:runpod", "https://www.runpod.io/pricing", "REST API v2; community + secure cloud", "2027-01-01"),
    Source("Vast.ai", "marketplace", "consumer + datacenter GPUs from many hosts", "-", "native:vast",
           "https://vast.ai/pricing", "usually the cheapest $/h; pick reliable, verified hosts", "2027-01-01"),
    Source("Lambda", "cloud", "A10, A100, H100, GH200, B200", "-", "skypilot:lambda", "https://lambda.ai/pricing"),
    Source("Nebius", "cloud", "H100, H200, B200", "-", "skypilot:nebius", "https://nebius.com/prices"),
    Source("Fluidstack", "cloud", "A100, H100, H200", "-", "skypilot:fluidstack", "https://www.fluidstack.io"),
    Source("Cudo Compute", "cloud", "A40, A100, H100", "-", "skypilot:cudo", "https://www.cudocompute.com"),
    Source("Shadeform", "marketplace", "aggregates ~20 GPU clouds behind one API", "-", "skypilot:shadeform",
           "https://www.shadeform.ai"),
    Source("Prime Intellect", "marketplace", "aggregated H100/A100 across providers", "-",
           "skypilot:primeintellect", "https://www.primeintellect.ai"),
    Source("Verda (ex DataCrunch)", "cloud", "A100, H100, H200, B200", "-", "skypilot:verda", "https://verda.com"),
    Source("Seeweb", "cloud", "EU GPUs", "-", "skypilot:seeweb", "https://www.seeweb.it"),
    Source("Together AI clusters", "cloud", "H100, H200, B200 clusters", "-", "skypilot:kubernetes",
           "https://www.together.ai", "exposed as Kubernetes"),
    Source("CoreWeave", "cloud", "H100, H200, GB200", "-", "skypilot:kubernetes", "https://www.coreweave.com",
           "via Kubernetes or Slurm (SUNK)"),
    Source("TensorDock", "marketplace", "consumer + datacenter GPUs", "-", "agent", "https://www.tensordock.com",
           "start a VM, paste the join line into its startup script"),
    Source("Hyperbolic", "marketplace", "H100, H200, RTX 4090", "-", "agent", "https://www.hyperbolic.ai"),
    Source("Thunder Compute", "cloud", "A100, H100 (virtualised)", "-", "agent", "https://www.thundercompute.com"),
    Source("SF Compute", "marketplace", "H100/H200 by the hour, spot-like", "-", "agent",
           "https://sfcompute.com", "Kubernetes nodes: also skypilot:kubernetes"),
    Source("Salad", "marketplace", "consumer GPUs (RTX 30/40 series)", "-", "agent", "https://salad.com",
           "containers; set the join line as the container command"),
    Source("Akash Network", "marketplace", "decentralised consumer + datacenter GPUs", "-", "agent",
           "https://akash.network", "SDL deployment running the join line"),
    # --- hyperscalers (your account, on-demand or spot)
    Source("AWS", "cloud", "T4 (g4dn), A10G (g5), L4 (g6), L40S, A100, H100, H200, Trainium", "-",
           "skypilot:aws", "https://aws.amazon.com/ec2/instance-types/", "spot: add @spot"),
    Source("Google Cloud", "cloud", "T4, L4, A100, H100, H200, B200, TPUs", "$300 trial credit", "skypilot:gcp",
           "https://cloud.google.com/compute/gpus-pricing"),
    Source("Azure", "cloud", "T4, A10, A100, H100, MI300X", "$200 trial credit", "skypilot:azure",
           "https://azure.microsoft.com/pricing/details/virtual-machines/"),
    Source("Oracle Cloud", "cloud", "A10, A100, H100, MI300X", "trial credit", "skypilot:oci",
           "https://www.oracle.com/cloud/compute/gpu/"),
    Source("IBM Cloud", "cloud", "L4, L40S, H100", "-", "skypilot:ibm", "https://www.ibm.com/cloud/gpu"),
    Source("DigitalOcean (Paperspace)", "cloud", "H100, L40S, RTX 6000 Ada", "-", "skypilot:paperspace",
           "https://www.digitalocean.com/products/gpu-droplets"),
    # --- your own hardware
    Source("This machine", "own", "CUDA GPU or Apple MPS", "free", "native:local", ""),
    Source("SSH hosts", "own", "workstations, lab servers, friends' PCs", "free", "native:ssh", "",
           "GPU_SWARM_SSH_HOSTS or ~/.config/gpu-swarm/hosts"),
    Source("Kubernetes cluster", "own", "whatever the cluster has", "-", "skypilot:kubernetes", ""),
    Source("Slurm / HPC cluster", "own", "university or company HPC", "allocation", "skypilot:slurm", "",
           "or sbatch a job that runs the join line"),
    Source("Anything else", "own", "any Linux box or notebook with outbound HTTPS", "-", "agent", "",
           "gpu-swarm pool join <pool> prints the line"),
]


def sources(kind: str | None = None, route: str | None = None) -> list[Source]:
    out = SOURCES
    if kind:
        out = [s for s in out if s.kind == kind]
    if route:
        out = [s for s in out if s.route.split(":")[0] == route]
    return out


def format_catalog(rows: list[Source]) -> str:
    lines = [f"{'source':<28}{'kind':<12}{'route':<22}{'free':<24}gpus"]
    for s in rows:
        lines.append(f"{s.name[:27]:<28}{s.kind:<12}{s.route:<22}{s.free[:23]:<24}{s.gpus}")
    n_native = sum(1 for s in rows if s.route.startswith("native"))
    n_sky = sum(1 for s in rows if s.route.startswith("skypilot"))
    n_agent = sum(1 for s in rows if s.route == "agent")
    n_ver = sum(1 for s in rows if s.verified)
    lines.append(f"\n{len(rows)} sources ({n_ver} verified against the provider's page): {n_native} native, {n_sky} through SkyPilot, {n_agent} through "
                 "`gpu-swarm agent` (paste the line from `gpu-swarm pool join`).")
    return "\n".join(lines)


def as_dicts(rows: list[Source]) -> list[dict]:
    return [{"id": s.id, **asdict(s)} for s in rows]


DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def document() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "license": "CC0-1.0",
        "source": "https://github.com/neeland/free-gpu-swarm/blob/main/src/gpu_swarm/catalog.py",
        "sources": as_dicts(SOURCES),
    }


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    text = json.dumps(document(), indent=2, ensure_ascii=False) + "\n"
    if "--write" in argv:
        DATA_DIR.mkdir(exist_ok=True)
        (DATA_DIR / "gpu-sources.json").write_text(text, encoding="utf-8")
        print(f"wrote {DATA_DIR / 'gpu-sources.json'} ({len(SOURCES)} sources)")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
