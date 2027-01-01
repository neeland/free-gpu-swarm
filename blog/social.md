# Launch posts (edit freely)

## Hugging Face post (hf.co/posts)

I'm giving the community free-gpu-swarm 🫧

It trains one model, or shares one batch job, across every free GPU you can reach: Kaggle's 2×T4,
Colab, Lightning, Studio Lab, your own boxes, and paid sources only if you ask. Workers sync through
the Hub with async DiLoCo, so there's no shared network, SSH or open ports.

• free by default, paid only with --allow-paid and a budget cap
• `gpu-swarm setup` walks you through every account
• one outbound-only agent connects anything to a pool
• open CC0 catalog of 38 GPU sources, plus an explorer where each source is a ball

CI also caught async Nesterov diverging when workers run in lockstep, so it now uses Delayed
Nesterov (Liu et al., 2024).

github.com/neeland/free-gpu-swarm

## X / Bluesky (short)

Free GPUs are everywhere, just scattered. free-gpu-swarm pools Kaggle, Colab, Lightning, your own
machines (and paid clouds, only if you ask) into one training run over the @huggingface Hub.
Async DiLoCo, one-line agents, and an open map of 38 GPU sources. MIT + CC0 🫧
github.com/neeland/free-gpu-swarm

## LinkedIn

I've open-sourced free-gpu-swarm, a tool that pools free GPU compute (Kaggle, Colab, Lightning AI,
SageMaker Studio Lab, your own hardware) into a single training run or batch job, coordinated
through the Hugging Face Hub.

Three things I'm most happy with:
1. Free by default. Nothing paid starts without an explicit flag and a budget cap.
2. Any machine joins with one line and outbound HTTPS only. No VPN or SSH.
3. An open, CC0 dataset of 38 GPU sources with an interactive explorer.

The most interesting part was a bug CI found. On small runners the workers fell into strict
rotation, and per-merge Nesterov momentum made the shared model diverge. The fix, Delayed Nesterov
from Liu et al. (2024), took the failing case from a 1.9× to a 300–500× loss reduction.

Contributions very welcome, especially corrections to the GPU catalog.
github.com/neeland/free-gpu-swarm
