"""Split one training run across free GPU tiers with async DiLoCo over the HF Hub."""

from .platforms import detect, gpu_label, spec
from .secrets import load_secrets
from .store import Conflict, HubStore, LocalStore, open_store
from .swarm import JoinInfo, Swarm, SwarmConfig, outer_step

__all__ = ["Swarm", "SwarmConfig", "JoinInfo", "outer_step", "open_store", "HubStore", "LocalStore",
           "Conflict", "load_secrets", "detect", "gpu_label", "spec"]
__version__ = "0.1.0"
