---
title: gpu-swarm eval
emoji: 🐝
sdk: gradio
app_file: app.py
pinned: false
---

Samples from the latest global model of a gpu-swarm run. Set the Space variable
`SWARM_REPO` (and secret `HF_TOKEN` if the model repo is private), then choose
ZeroGPU hardware. ZeroGPU only runs inference (60 s per call, a few minutes a
day), so the swarm uses it to look at the model, not to train it.
