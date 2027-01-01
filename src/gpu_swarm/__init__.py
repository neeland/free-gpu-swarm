"""Split one training run across free GPU tiers with async DiLoCo over the HF Hub."""

from .platforms import detect, gpu_label, spec
from .secrets import load_secrets
from .store import Conflict, HubStore, LocalStore, open_store
from .swarm import JoinInfo, Swarm, SwarmConfig, outer_step

__all__ = [
           "Conflict",
           "HubStore",
           "JoinInfo",
           "LocalStore",
           "Swarm",
           "SwarmConfig",
           "detect",
           "gpu_label",
           "load_secrets",
           "open_store",
           "outer_step",
           "spec",
]
__version__ = "0.2.0"
