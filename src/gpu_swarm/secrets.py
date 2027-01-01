"""Pull HF_TOKEN / WANDB_API_KEY out of whatever secret store the platform has.

Lookup order (first value wins, existing env vars are never overwritten):

1. the process environment
2. the platform's secret store (Kaggle Secrets, Colab userdata)
3. a ``KEY=VALUE`` file (``$GPU_SWARM_ENV_FILE``, ``./.env``, then ``~/.config/gpu-swarm/env``,
   which ``gpu-swarm setup`` writes with 0600 permissions)
4. local credential stores: ``~/.cache/huggingface/token`` for ``HF_TOKEN`` and
   ``~/.netrc`` (plus ``$WANDB_BASE_URL``) for ``WANDB_API_KEY``.

Values are copied into ``os.environ`` so subprocesses inherit them. They are
never printed.
"""

from __future__ import annotations

import netrc
import os
from pathlib import Path

from .platforms import detect

REQUIRED = ("HF_TOKEN", "WANDB_API_KEY")


def _from_platform(name: str, platform: str) -> str | None:
    try:
        if platform == "kaggle":
            from kaggle_secrets import UserSecretsClient  # type: ignore

            return UserSecretsClient().get_secret(name)
        if platform == "colab":
            from google.colab import userdata  # type: ignore

            return userdata.get(name)
    except Exception:  # noqa: BLE001 - secret not attached / notebook access not granted
        return None
    return None


def user_env_file() -> Path:
    return Path(os.environ.get("GPU_SWARM_CONFIG_DIR", "~/.config/gpu-swarm")).expanduser() / "env"


def save_secret(name: str, value: str) -> Path:
    """Store KEY=VALUE in the per-user env file (created 0600), replacing any old value."""
    path = user_env_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    if path.exists():
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
                 if ln.strip().removeprefix("export ").partition("=")[0].strip() != name]
    lines.append(f"{name}={value}")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(path, 0o600)
    os.environ[name] = value
    return path


def _from_env_file(name: str) -> str | None:
    """KEY=VALUE lines from $GPU_SWARM_ENV_FILE, ./.env, then the per-user file written by `gpu-swarm setup`."""
    for path in (os.environ.get("GPU_SWARM_ENV_FILE"), ".env", str(user_env_file())):
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    k, sep, v = line.strip().partition("=")
                    if sep and k.strip().removeprefix("export ").strip() == name:
                        val = v.strip().strip("'\"")
                        if val:
                            return val
        except OSError:
            continue
    return None


def _from_hf_token_file(name: str) -> str | None:
    if name != "HF_TOKEN":
        return None
    paths = []
    if os.environ.get("HF_TOKEN_PATH"):
        paths.append(os.environ["HF_TOKEN_PATH"])
    paths.append(str(Path.home() / ".cache" / "huggingface" / "token"))
    for p in paths:
        try:
            token = Path(p).expanduser().read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if token:
            return token
    return None


def _from_netrc(name: str) -> str | None:
    if name != "WANDB_API_KEY":
        return None
    hosts = []
    base = os.environ.get("WANDB_BASE_URL")
    if base:
        # https://api.wandb.ai -> api.wandb.ai
        hosts.append(base.split("://", 1)[-1].split("/", 1)[0])
    hosts += ["api.wandb.ai", "api.forge.coreweave.com"]
    try:
        auths = netrc.netrc()
    except (FileNotFoundError, netrc.NetrcParseError, OSError):
        return None
    for host in hosts:
        try:
            a = auths.authenticators(host)
        except Exception:  # noqa: BLE001 - malformed netrc entry
            a = None
        if a and a[2]:
            return a[2]
    return None


def resolve_secret(name: str, platform: str | None = None) -> str | None:
    """Return the value of ``name`` from the first source that has it."""
    if os.environ.get(name):
        return os.environ[name]
    platform = platform or detect()
    for fn in (lambda: _from_platform(name, platform), lambda: _from_env_file(name),
               lambda: _from_hf_token_file(name), lambda: _from_netrc(name)):
        try:
            val = fn()
        except Exception:  # noqa: BLE001 - a broken optional source must not stop the rest
            val = None
        if val:
            return val
    return None


def load_secrets(names=REQUIRED, platform: str | None = None) -> dict[str, bool]:
    """Copy platform/local secrets into os.environ, so subprocesses inherit them.

    Returns which names are now available. Never prints values.
    """
    platform = platform or detect()
    for name in names:
        if not os.environ.get(name):
            val = resolve_secret(name, platform)
            if val:
                os.environ[name] = val
    return {n: bool(os.environ.get(n)) for n in names}
