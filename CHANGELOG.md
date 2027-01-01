# Changelog

All notable changes. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project uses [Semantic Versioning](https://semver.org/).

## [0.2.0] - unreleased

### Added
- **Pools and agents**: one control plane that any machine joins with `gpu-swarm agent --pool`
  (outbound HTTPS only). Tasks fan out to every matching agent (`--replicas all`) or N at a time,
  with hardware requirements, heartbeats, dead-agent recovery, `close` and `drain`.
- Backends: Vast.ai, RunPod, Modal, SkyPilot (20+ clouds, Kubernetes, Slurm), SSH hosts, HF Jobs.
- `gpu-swarm setup`: guided account setup, free providers first.
- `gpu-swarm catalog` and the open data file `data/gpu-sources.json` (38 GPU sources).
- `plan`, `fleet` and `audit` commands.
- CI, release workflow (PyPI Trusted Publishing), contributor docs.

### Changed
- Renamed to **free-gpu-swarm**. The `gpu_swarm` module and the `gpu-swarm` command are unchanged.
- Free compute only by default, per accelerator. Paid needs `--allow-paid` and `--budget-usd`.

### Fixed
- **Async DiLoCo diverged when workers ran at similar speeds.** In strict rotation every merge has
  staleness N−1, and per-merge Nesterov amplified the step (found by CI on 2-CPU runners: 1.9× loss
  reduction instead of 300×). New swarms use Delayed Nesterov (Liu et al., 2024, Alg. 3), with momentum
  updated every N = active-workers merges. A toy test shows classic diverging for 3–16 workers while
  Delayed converges. Existing swarms keep their recorded optimizer.
- Remote installs used the pip spec `git+https://...[train]`, which pip can't clone. They now use
  `free-gpu-swarm[train] @ git+https://...`.
- Colab CLI install hint (`google-colab-cli`).
- RunPod client refuses a non-https API URL, so the API key can't leak to `file://` or plain http.

## [0.1.0]

- Async DiLoCo across Kaggle, Colab, Lightning and Paperspace over the HF Hub, W&B tracking,
  `map` work queue, `avail` / `acquire`.
