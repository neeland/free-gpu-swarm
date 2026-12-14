"""Pull HF_TOKEN / WANDB_API_KEY out of whatever secret store the platform has."""

from __future__ import annotations

import os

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
    except Exception:  # secret not attached / notebook access not granted
        return None
    return None


def _from_env_file(name: str) -> str | None:
    """KEY=VALUE lines from $GPU_SWARM_ENV_FILE, else ./.env (the first one that exists)."""
    for path in (os.environ.get("GPU_SWARM_ENV_FILE"), ".env"):
        if path and os.path.isfile(path):
            for line in open(path):
                k, sep, v = line.strip().partition("=")
                if sep and k.strip().removeprefix("export ").strip() == name:
                    return v.strip().strip("'\"") or None
            return None
    return None


def load_secrets(names=REQUIRED, platform: str | None = None) -> dict[str, bool]:
    """Copy platform secrets (or a .env file's) into os.environ, so subprocesses inherit them.

    Returns which names are now available. Never prints values.
    """
    platform = platform or detect()
    for name in names:
        if not os.environ.get(name):
            val = _from_platform(name, platform) or _from_env_file(name)
            if val:
                os.environ[name] = val
    return {n: bool(os.environ.get(n)) for n in names}
