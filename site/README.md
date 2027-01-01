---
title: free-gpu-swarm explorer
emoji: 🫧
colorFrom: green
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Every free and paid GPU source, one ball each
tags:
  - gpu
  - compute
  - distributed-training
  - open-data
  - visualization
---

# free-gpu-swarm explorer

Every place to get GPU compute (free tiers, monthly credits, marketplaces, clouds, your own hardware)
is one ball. Filter by kind, how it connects or GPU family, slice it into clusters, and switch views:
**Clusters, Orbit, Constellation, Spectrum, Matrix, Table**. Click a ball to get the command that
connects it to a free-gpu-swarm pool. Views and filters live in the URL, so any slice can be shared.

Data: [`gpu-sources.json`](https://github.com/neeland/free-gpu-swarm/blob/main/data/gpu-sources.json) (CC0), generated from
[`catalog.py`](https://github.com/neeland/free-gpu-swarm/blob/main/src/gpu_swarm/catalog.py).
Corrections welcome through the [issue form](https://github.com/neeland/free-gpu-swarm/issues/new?template=new_provider.yml).
