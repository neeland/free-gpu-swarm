# free-gpu-swarm

[![ci](https://github.com/neeland/free-gpu-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/neeland/free-gpu-swarm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Open data: CC0](https://img.shields.io/badge/catalog-CC0-green.svg)](data/gpu-sources.json)

> Formerly `gpu-swarm`. The Python module (`gpu_swarm`) and the `gpu-swarm` command keep their names;
> `free-gpu-swarm` works as a command too.

**Free compute by default.** Every command uses only free GPUs (Kaggle, Colab's free T4, Lightning's
free credits, your SSH hosts and local machine) unless you pass `--allow-paid` (or set
`GPU_SWARM_ALLOW_PAID=1`). Even then nothing paid starts without `--budget-usd N`, and the planner
fills free capacity first. Colab GPUs other than T4 count as paid, because they spend compute units.

**Train one model, or share one job, on every GPU you can reach, all at once:** free tiers (Kaggle
2×T4, Colab, Lightning AI, Paperspace, HF ZeroGPU for sampling), GPU marketplaces (RunPod, Vast.ai),
Modal, 20+ clouds through SkyPilot (AWS, GCP, Azure, Lambda, Nebius, Kubernetes, Slurm …), your own
machines over SSH, and anything else with outbound HTTPS through a one-line agent. Each session
pushes its progress to the Hugging Face Hub and W&B shows every worker on one dashboard.

```
   Kaggle 2×T4 ─┐                                   ┌─> W&B group: every worker, one x-axis
   Colab T4 ────┤  pull θ  ─ train 30 min ─  merge  │   (global tokens)
   Lightning ───┼──────────────────────────────────>┤
   Paperspace ──┘        (async DiLoCo)             └─> HF Hub repo: swarm.json + global/ weights
                                                            └─> ZeroGPU Space samples the latest θ
```

## Why not just DDP?

These platforms have no inbound networking and no SSH, and they sit on different continents.
Synchronous data parallelism needs an all-reduce on every step, so it can't work across them.
**DiLoCo** (Douillard et al., 2023) shows you can instead train locally for hundreds of steps,
then average *pseudo-gradients* (`θ_start − θ_local`) with an outer Nesterov optimizer. That cuts
communication by about 500×, which brings it within reach of a git commit. gpu-swarm uses the
**asynchronous** version (cf. Liu et al., 2024): there's no barrier. Each worker merges when it is
ready, against whatever the newest global model is:

- **Parameter server = HF Hub model repo.** `create_commit(parent_commit=…)` acts as
  compare-and-swap. If two workers race, one wins and the other re-reads and redoes its merge.
- **Merge weight** = `min(1, tokens/ref) / active_workers / (1+staleness)^0.5`. Slow GPUs still
  help without pulling the model backwards, and stale updates are discounted.
- **Within a worker**, accelerate DDP uses every local GPU (both of Kaggle's T4s). Per-worker
  batch size stays fixed whatever the GPU count.
- **Sessions end cleanly.** Each platform has a session budget (Kaggle 11.5 h, Paperspace 5.5 h …).
  The worker does a final sync 10 minutes before the provider would kill it. If it is preempted,
  you lose at most one sync interval of work.

## Quick start

```bash
pip install "free-gpu-swarm[train] @ git+https://github.com/neeland/free-gpu-swarm"
export HF_TOKEN=hf_...   WANDB_API_KEY=...       # HF token needs WRITE scope
gpu-swarm doctor

# 1. CPU smoke test with no quota used and nothing uploaded
gpu-swarm launch -m gpu_swarm.examples.tiny_lm --target file:///tmp/swarm-smoke \
  --max-steps 4 --micro-batch 1 --global-batch 1 --seq-len 64 --sync-steps 2 --shuffle-buffer 50 --wandb-project ""
gpu-swarm status file:///tmp/swarm-smoke

# 2. Start workers, all with the SAME --target
gpu-swarm kaggle --slug <kaggle-user>/swarm-worker -- --target <hf-user>/smollm-fineweb-swarm
gpu-swarm lightning --machine T4 -- --target <hf-user>/smollm-fineweb-swarm
#    Colab / Paperspace: open notebooks/swarm_worker.ipynb, set TARGET, Run all

# 3. Watch, stop
gpu-swarm status <hf-user>/smollm-fineweb-swarm
gpu-swarm stop   <hf-user>/smollm-fineweb-swarm     # every worker exits at its next sync
```

The built-in example continues pretraining **SmolLM2-135M on raw FineWeb** (`sample-10BT`),
which is real, noisy web text. To use your own model, see
[`skill/gpu-swarm/references/api.md`](skill/gpu-swarm/references/api.md): it takes four calls
(`join`, `tick`, `log`, `leave`).

## One massive system: pools and agents

Everything above *pushes* work onto a machine gpu-swarm started. A **pool** turns it around: every
machine runs one outbound-only agent that *pulls* work, so the way in is the same for a Kaggle
notebook, a Vast.ai container, an AWS box, a Slurm node or a friend's gaming PC. No inbound ports,
SSH or VPN; only HTTPS to the Hub.

```
                ┌──────────── pool.json on the HF Hub (CAS commits) ────────────┐
                │ agents: gpus, VRAM, $/h, heartbeat   tasks: argv, replicas,   │
                │                                      requirements, runs       │
                └──────▲───────────────▲──────────────▲──────────────▲──────────┘
      pool up ─────────┤               │              │              │  paste `pool join`
   (free first, paid   │               │              │              │
    within budget)  Kaggle/Lightning  Vast/RunPod   SkyPilot:       Studio Lab, TensorDock,
                    SSH hosts, local  Modal         AWS/GCP/Azure/  Salad, Akash, HPC,
                                                    Lambda/k8s/...  anything with HTTPS
```

```bash
gpu-swarm catalog                              # 38 GPU sources and how each connects
gpu-swarm pool create you/pool                 # prints the line to paste on any machine
gpu-swarm pool submit you/pool -- launch -m gpu_swarm.examples.tiny_lm --target you/run
gpu-swarm pool up you/pool --on kaggle,lightning,ssh,local --max-hours 3                  # free capacity
gpu-swarm pool up you/pool --on vast,runpod,skypilot --allow-paid --budget-usd 20 --max-hours 2
gpu-swarm pool join you/pool --notebook        # for Colab / Paperspace / Studio Lab / anything else
gpu-swarm pool status you/pool                 # agents, GPUs, VRAM, $/h, tasks
gpu-swarm pool drain you/pool                  # everyone finishes and exits
```

A task with `--replicas all` (the default) runs on every matching agent, including agents that
join later, which is what a DiLoCo run or a `map work` queue wants. `--replicas N` keeps N
running and moves a replica to another agent if one goes silent. Tasks can require
`--min-gpus`, `--min-mem-gb`, `--gpu-name A100,H100`, `--platform`, `--require-label` or
`--max-usd-per-hour`. `pool close <task>` stops it everywhere at the next heartbeat.

## Find and acquire compute, share any job

```bash
gpu-swarm avail                       # per backend: signed in, quota/balance, can it start a GPU
gpu-swarm acquire --on kaggle,colab,lightning --max-hours 2 --gpus colab=A100,L4,T4 -- <gpu-swarm command>
```

`acquire` tries each backend's accelerators in fallback order, runs the command, and **always** stops
the machine. It sets a provider-side max runtime where one exists, plus a local watchdog and a
`finally: stop`.

For work that isn't training, `gpu-swarm map` spreads a list of items over every acquired GPU using a
work queue on the HF Hub. Items are claimed by compare-and-swap commit. A worker that dies has its
items requeued when the lease expires. Outputs land in `outputs/<id>/`.

```bash
gpu-swarm map create you/img2mesh --inputs imgs/*.png --setup "pip install -q my3d" --run "my3d {input} -o {out}"
gpu-swarm acquire --on kaggle,colab -- map work you/img2mesh
gpu-swarm map status you/img2mesh && gpu-swarm map fetch you/img2mesh --out results/
```

## Claude Code skill

`skill/gpu-swarm/` is a Claude Code skill. Install it with:

```bash
ln -s "$PWD/skill/gpu-swarm" ~/.claude/skills/gpu-swarm
```

Then ask something like *"train this on all my free GPUs"*. Claude will run `doctor`, do a smoke
test, launch the Kaggle and Lightning workers headless, give you the notebook for Colab and
Paperspace, and monitor the run with `status` and W&B.

## Platforms

| | GPU | Free quota | Session | Role |
|---|---|---|---|---|
| Kaggle | 2× T4 | ~30 h/week | 12 h | main worker (headless with `gpu-swarm kaggle`) |
| Colab | T4 | dynamic | 12 h, 90 min idle | worker (notebook) |
| Lightning AI | T4 / A10G | ~22 T4-h/month | sleeps after 4 h idle | worker (headless with `gpu-swarm lightning`) |
| Paperspace | M4000 8 GB | unlisted | 6 h | slow worker (fp32) |
| HF ZeroGPU | RTX PRO 6000 | 5 min/day | 60 s/call | **eval only**: `spaces/zerogpu_eval` |
| Modal | T4 … B200, up to 8/container | $30/month on Starter | 24 h/call | paid worker (`--allow-paid`) |
| Vast.ai | consumer + datacenter GPUs | – | until destroyed (self-destroys on exit) | paid worker, cheapest $/h |
| RunPod | RTX 3090 … H200 | – | `stopAt` = `--max-hours` | paid worker |
| SkyPilot | AWS, GCP, Azure, Lambda, Nebius, k8s, Slurm, … | your account / trial credits | `--down` after the job | paid worker, spot with `@spot` |
| SSH hosts | your machines | free | remote `timeout` | worker |

Limits and gotchas: [`skill/gpu-swarm/references/platforms.md`](skill/gpu-swarm/references/platforms.md).
Check each provider's terms of service before you use it: some free tiers limit how they may be used.

## Costs and limits, honestly

- Every sync uploads fp32 weights + momentum (≈ 8 bytes/param, about 1.1 GB for 135M). That is
  fine for models up to roughly 1B params on these connections. Beyond that, raise `--sync-minutes`.
- The outer optimizer is **Delayed Nesterov** (Liu et al., 2024, Algorithm 3). Workers of similar
  speed fall into a rotation where every merge is N−1 versions stale, and applying Nesterov once per
  merge then amplifies the step until training diverges. We reproduced this in CI: loss fell only 1.9×
  instead of 300×. Delayed Nesterov takes plain steps and updates the momentum once every N merges
  (N = active workers). Swarms created before 0.2 keep the classic step.
- Inner optimizer state (AdamW moments) stays on each worker and is lost when its session ends.
  The next session re-warms it (`--warmup`), as in DiLoCo.

## Layout

```
src/gpu_swarm/swarm.py        async DiLoCo: join / tick / sync / leave, outer step, W&B
src/gpu_swarm/store.py        HF Hub + local stores with compare-and-swap commits
src/gpu_swarm/platforms.py    platform detection, session budgets, GPU info
src/gpu_swarm/secrets.py      Kaggle/Colab secret stores -> env
src/gpu_swarm/compute.py      avail / plan / acquire; free backends: local, Kaggle, Colab, Lightning, HF Jobs (+ ZeroGPU, Paperspace status)
src/gpu_swarm/cloud.py        paid + own-hardware backends: Vast.ai, RunPod, Modal, SkyPilot (20+ clouds), SSH
src/gpu_swarm/pool.py         pool control plane + pull-based agent: any machine joins with one line
src/gpu_swarm/catalog.py      every known GPU source and its route (native / skypilot / agent)
src/gpu_swarm/fleet.py        run one command on every slot of a plan; fleet.json ledger
src/gpu_swarm/audit.py        verify ledgers and logs, estimate cost
src/gpu_swarm/jobs.py         map: Hub work queue with leases, retries, outputs
src/gpu_swarm/cli.py          doctor, avail, plan, acquire, fleet, audit, catalog, agent, pool, map, status, stop, resume, launch, kaggle, lightning
src/gpu_swarm/examples/       tiny_lm: SmolLM2-135M on FineWeb
notebooks/swarm_worker.ipynb  one notebook for Kaggle / Colab / Paperspace / Lightning
spaces/zerogpu_eval/          Gradio Space that samples the latest global model
skill/gpu-swarm/              Claude Code skill
tests/                        DiLoCo convergence; queue; pool (fan-out, replicas, requirements, dead agents, close, drain); backend request shapes
```

## Get set up in one command

```bash
pip install "free-gpu-swarm[train] @ git+https://github.com/neeland/free-gpu-swarm"
gpu-swarm setup            # HF + W&B + every free provider, one at a time
gpu-swarm setup --paid     # add Modal, Vast.ai, RunPod, SkyPilot
gpu-swarm setup --check    # checklist only
```

## Explorer

[`site/index.html`](site/index.html) shows every GPU source as a ball. Filter and slice them, then switch between
Clusters, Orbit, Constellation, Spectrum, Matrix and Table views. Click a ball to get the command that connects it.
Open the file locally or deploy `site/` as a static Hugging Face Space. There's also a write-up in [`blog/`](blog/free-gpu-swarm.md).

![explorer](blog/assets/explorer-constellation.png)

## Open data

[`data/gpu-sources.json`](data/gpu-sources.json) lists 38 GPU sources (free tiers, credits, marketplaces,
clouds, own hardware), each with how it connects. It's released under CC0 with a
[JSON Schema](data/gpu-sources.schema.json), and each entry has a `verified` date (or `null` if no one has
checked it yet). Corrections are very welcome: use the *Add or correct a GPU source* issue form.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The ground rules: free by default, never leave a machine running,
secrets stay secret, outbound connections only. Security reports: [SECURITY.md](SECURITY.md).
If this helps your research, see [CITATION.cff](CITATION.cff).

## License

Code: MIT. Catalog data: CC0.
