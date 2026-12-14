"""Start a Lightning AI Studio on a GPU and run a swarm worker inside it.

Uses the lightning_sdk (``pip install lightning-sdk``; log in with
``lightning login``). Put HF_TOKEN and WANDB_API_KEY in your teamspace
secrets so they show up as environment variables in the Studio: nothing
secret is passed on the command line.
"""

from __future__ import annotations

import shlex


def run(a) -> int:
    try:
        from lightning_sdk import Machine, Studio
    except ImportError:
        print("pip install lightning-sdk  (then: lightning login)")
        return 1
    machine = getattr(Machine, a.machine)
    studio = Studio(name=a.studio, teamspace=a.teamspace, user=a.user, create_ok=True)
    print(f"starting studio {a.studio} on {a.machine} ...")
    studio.start(machine)
    cmd = (f"pip install -q {shlex.quote(a.src + '[train]')} && "
           f"gpu-swarm launch -m gpu_swarm.examples.tiny_lm {shlex.join(a.args or [])}")
    print("+", cmd)
    try:
        print(studio.run(cmd))
    finally:
        if not a.keep_running:
            print("stopping studio (saves credits)")
            studio.stop()
    return 0
