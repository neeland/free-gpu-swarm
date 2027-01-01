"""`gpu-swarm setup`: one guided pass through every account, free ones first.

For each provider it checks whether you're already set up (the same checks
`gpu-swarm avail` makes). If you aren't, it shows the few steps involved, can
open the sign-up page, install the tool, run the provider's own login, or take
an API key (hidden input) and keep it in ``~/.config/gpu-swarm/env`` with 0600
permissions. Nothing is ever printed back.

    gpu-swarm setup              # required + free accounts, interactively
    gpu-swarm setup --paid       # also Modal, Vast.ai, RunPod, SkyPilot
    gpu-swarm setup --check      # checklist only, no prompts
    gpu-swarm setup kaggle modal # just these
"""

from __future__ import annotations

import getpass
import shutil
import subprocess
import sys
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

TIERS = ("required", "free", "paid")


@dataclass
class Step:
    key: str
    title: str
    tier: str                      # required | free | paid
    why: str
    url: str
    todo: list[str]                # what the human does, in order
    install: list[str] = field(default_factory=list)   # shell command(s); empty if nothing to install
    login: list[str] | None = None                     # interactive provider command, e.g. ["hf", "auth", "login"]
    env_key: str | None = None                         # or: ask for this env var (an API key) and save it
    optional_note: str = ""


def _pip(*pkgs: str) -> str:
    if shutil.which("uv"):
        return f"uv pip install --python {sys.executable} " + " ".join(pkgs)
    return f"{sys.executable} -m pip install " + " ".join(pkgs)


STEPS: list[Step] = [
    Step("hf", "Hugging Face (WRITE token)", "required",
         "The Hub is the shared brain: model weights, queues, pools and logs all live in your repos.",
         "https://huggingface.co/settings/tokens",
         ["Create a free account at huggingface.co/join and confirm your email",
          "Settings > Access Tokens > Create new token > type **Write** (not Read)",
          "Paste it when asked"],
         login=["hf", "auth", "login"], env_key="HF_TOKEN"),
    Step("wandb", "Weights & Biases", "required",
         "One dashboard for every worker's loss curve. Free for personal use. Skip it with --wandb-project ''.",
         "https://wandb.ai/authorize",
         ["Sign up at wandb.ai (free)", "Copy your API key from wandb.ai/authorize", "Paste it when asked"],
         env_key="WANDB_API_KEY"),
    Step("kaggle", "Kaggle: 2x T4, ~30 GPU-h/week", "free",
         "The best free worker: two T4s per session, 12 h sessions, runs headless.",
         "https://www.kaggle.com/settings",
         ["Sign up at kaggle.com", "Settings > Phone verification (needed for GPUs and internet in kernels)",
          "Settings > API > Create New Token, then paste the token when asked"],
         install=[_pip("kaggle>=1.6", "six")], env_key="KAGGLE_API_TOKEN",
         optional_note="A downloaded kaggle.json in ~/.kaggle/ works too."),
    Step("colab", "Google Colab: free T4", "free",
         "A free T4 when Google has capacity. Headless through Google's Colab CLI.",
         "https://colab.research.google.com",
         ["Open colab.research.google.com once in a browser and accept the terms",
          "Install the CLI, then sign in and tick EVERY box on Google's consent page"],
         install=["uv tool install google-colab-cli" if shutil.which("uv") else _pip("google-colab-cli")],
         login=["colab", "whoami"]),
    Step("lightning", "Lightning AI: monthly free credits", "free",
         "T4/L4/L40S Studios that gpu-swarm starts and always stops.",
         "https://lightning.ai/sign-up",
         ["Sign up at lightning.ai (the free tier asks for a verified card before GPUs work)",
          "Install the SDK and run the login it opens in your browser"],
         install=[_pip("lightning-sdk")], login=["lightning", "login"]),
    Step("ssh", "Your own machines over SSH", "free",
         "Any box you can `ssh` into with a key: a desktop GPU, a lab server, a friend's PC.",
         "",
         ["Make sure `ssh user@host` works without a password (ssh-copy-id user@host)",
          "Enter the hosts when asked (saved to ~/.config/gpu-swarm/hosts)"]),
    Step("modal", "Modal: $30/month included", "paid",
         "Serverless T4 ... B200, up to 8 per container, per-second billing. Card required.",
         "https://modal.com/signup",
         ["Sign up at modal.com", "Install the client; `modal setup` opens the browser to link it"],
         install=[_pip("modal")], login=["modal", "setup"]),
    Step("vast", "Vast.ai marketplace", "paid",
         "Usually the cheapest $/h anywhere: rented from many hosts, filtered to reliable ones.",
         "https://cloud.vast.ai/manage-keys/",
         ["Sign up at vast.ai and add credit (Billing)", "Create an API key at cloud.vast.ai/manage-keys",
          "Paste it when asked"],
         install=[_pip("vastai")], env_key="VAST_API_KEY"),
    Step("runpod", "RunPod", "paid",
         "On-demand RTX 4090 ... H200 pods that delete themselves when the worker exits.",
         "https://www.runpod.io/console/user/settings",
         ["Sign up at runpod.io and add credit (Billing)", "Settings > API Keys > Create (read/write)",
          "Paste it when asked"],
         env_key="RUNPOD_API_KEY"),
    Step("skypilot", "SkyPilot: AWS, GCP, Azure, Lambda, Nebius, Kubernetes, Slurm ...", "paid",
         "One backend for 20+ clouds using the accounts you already have (including trial credits).",
         "https://docs.skypilot.co/en/latest/getting-started/installation.html",
         ["Pick your clouds and install the matching extras (edit the command if you like)",
          "Sign in to each cloud's own CLI (aws configure, gcloud auth application-default login, az login, ...)",
          "`sky check` shows which clouds are enabled"],
         install=[_pip('"skypilot[aws,gcp,azure,lambda,runpod,kubernetes]"')], login=["sky", "check"]),
]


# ---------------------------------------------------------------- checks

def check(step: Step) -> tuple[bool, str]:
    """Is this provider ready? Uses the same checks as `gpu-swarm avail` (no GPUs are started)."""
    from .secrets import load_secrets

    if step.key == "hf":
        if not load_secrets(("HF_TOKEN",))["HF_TOKEN"]:
            return False, "no token"
        try:
            from huggingface_hub import whoami

            info = whoami()
            role = (info.get("auth", {}).get("accessToken", {}) or {}).get("role", "?")
            if role == "read":
                return False, f"{info['name']}: token is READ-only, make a WRITE token"
            return True, f"{info['name']} (token: {role})"
        except Exception as e:  # noqa: BLE001
            return False, f"token rejected ({e.__class__.__name__})"
    if step.key == "wandb":
        ok = load_secrets(("WANDB_API_KEY",))["WANDB_API_KEY"]
        return ok, "key found" if ok else "no key"
    from . import compute

    b = compute.BACKENDS.get(step.key)
    if b is None:
        return False, "unknown backend"
    st = compute._safe_avail(b, False)
    return st.signed_in, st.note or st.quota


def checklist(steps: list[Step]) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max(1, len(steps))) as ex:
        res = list(ex.map(check, steps))
    return [{"key": s.key, "title": s.title, "tier": s.tier, "ok": ok, "detail": d}
            for s, (ok, d) in zip(steps, res, strict=True)]


def format_checklist(rows: list[dict]) -> str:
    out, tier = [], None
    for r in rows:
        if r["tier"] != tier:
            tier = r["tier"]
            out.append(f"\n{ {'required': 'REQUIRED', 'free': 'FREE GPUs', 'paid': 'PAID (optional, --allow-paid)'}[tier] }")
        out.append(f"  [{'x' if r['ok'] else ' '}] {r['title']:<62} {str(r['detail'])[:70]}")
    done = sum(r["ok"] for r in rows)
    out.append(f"\n{done}/{len(rows)} ready.")
    return "\n".join(out)


def select(keys: list[str] | None, paid: bool) -> list[Step]:
    if keys:
        known = {s.key: s for s in STEPS}
        bad = [k for k in keys if k not in known]
        if bad:
            raise SystemExit(f"unknown provider(s): {', '.join(bad)}; choose from {', '.join(known)}")
        return [known[k] for k in keys]
    return [s for s in STEPS if paid or s.tier != "paid"]


# ---------------------------------------------------------------- interactive

def _ask(prompt: str, default: str = "y", inp: Callable[[str], str] = input) -> str:
    try:
        ans = inp(f"{prompt} [{'Y/n' if default == 'y' else 'y/N'}/q] ").strip().lower()
    except EOFError:
        return "q"
    return ans or default


def _sh(cmd: str | list[str]) -> int:
    print(f"  $ {cmd if isinstance(cmd, str) else ' '.join(cmd)}")
    try:
        return subprocess.call(cmd, shell=isinstance(cmd, str))
    except FileNotFoundError:
        print("  (command not found: install step first)")
        return 127


def save_ssh_hosts(hosts: list[str]) -> Path:
    from .secrets import user_env_file

    path = user_env_file().parent / "hosts"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.read_text().splitlines() if path.exists() else []
    keep = old + [h for h in hosts if h and h not in old]
    path.write_text("\n".join(keep) + "\n")
    return path


def run_step(step: Step, inp: Callable[[str], str] = input, secret_inp: Callable[[str], str] = getpass.getpass,
             open_url: Callable[[str], object] = webbrowser.open) -> bool:
    from .secrets import save_secret

    print(f"\n== {step.title}  ({step.tier})\n   {step.why}")
    for i, t in enumerate(step.todo, 1):
        print(f"   {i}. {t}")
    if step.optional_note:
        print(f"   note: {step.optional_note}")
    if step.url and _ask(f"   Open {step.url} in your browser?", "y", inp) == "y":
        open_url(step.url)
    for cmd in step.install:
        a = _ask("   Install the tool now?", "y", inp)
        if a == "q":
            return False
        if a == "y":
            _sh(cmd)
    if step.key == "ssh":
        raw = inp("   Hosts, comma separated (user@host gpus=N), blank to skip: ").strip()
        if raw:
            print(f"   saved to {save_ssh_hosts([h.strip() for h in raw.split(',')])}")
    if step.env_key:
        val = secret_inp(f"   Paste {step.env_key} (hidden, blank to skip): ").strip()
        if val:
            print(f"   saved to {save_secret(step.env_key, val)} (0600)")
            if step.key == "vast" and shutil.which("vastai"):
                subprocess.call(["vastai", "set", "api-key", val], stdout=subprocess.DEVNULL)
    elif step.login and _ask(f"   Run `{' '.join(step.login)}` now?", "y", inp) == "y":
        _sh(step.login)
    ok, detail = check(step)
    print(f"   -> {'READY' if ok else 'not ready yet'}: {detail}")
    return ok


def wizard(keys: list[str] | None = None, paid: bool = False, only_check: bool = False,
           inp: Callable[[str], str] = input) -> int:
    steps = select(keys, paid)
    rows = checklist(steps)
    print(format_checklist(rows))
    if only_check:
        return 0 if all(r["ok"] for r in rows if r["tier"] == "required") else 1
    todo = [s for s, r in zip(steps, rows, strict=True) if not r["ok"]]
    if not todo:
        print("\nEverything selected is set up.")
    for s in todo:
        a = _ask(f"\nSet up {s.title}?", "y" if s.tier != "paid" else "n", inp)
        if a == "q":
            break
        if a == "y":
            run_step(s, inp=inp)
    rows = checklist(steps)
    print("\n" + format_checklist(rows))
    print("\nNext:\n"
          "  gpu-swarm avail                      # what's usable right now\n"
          "  gpu-swarm pool create you/pool       # one pool for every machine\n"
          "  gpu-swarm pool up you/pool --max-hours 2   # free GPUs only (add --allow-paid --budget-usd N for paid)")
    return 0 if all(r["ok"] for r in rows if r["tier"] == "required") else 1
