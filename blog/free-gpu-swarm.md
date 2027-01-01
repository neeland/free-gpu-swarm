---
title: "free-gpu-swarm: one training run, every free GPU you can reach"
thumbnail: /blog/assets/explorer-orbit.png
authors:
- user: neelan
---

# free-gpu-swarm: one training run, every free GPU you can reach

There is a surprising amount of free GPU compute on the internet. Kaggle gives you two T4s for
about 30 hours a week. Colab hands out a T4 when it has capacity. Lightning AI has monthly credits,
Modal includes $30 of compute a month, SageMaker Studio Lab has a free T4, and Hugging Face
ZeroGPU lends big-GPU slices to demo Spaces. Then there's the GPU under your desk and the one in your
lab's server room.

Each of these is too small to train much on its own. Together they add up to a lot. They just
can't talk to each other: no shared network, no inbound ports, no SSH, different continents,
sessions that end after a few hours. **free-gpu-swarm** makes them act as one system, using the
one thing they can all reach: the Hugging Face Hub.

It's MIT licensed and on [GitHub](https://github.com/neeland/free-gpu-swarm). This post covers
how it works, the bug our CI found in the training algorithm, and what's still rough.

## Free by default

Every command uses free compute unless you pass `--allow-paid`, and even then nothing paid starts
without a `--budget-usd` cap. The rule applies per GPU as well as per provider. Colab's T4 is free, but
its A100 spends compute units you bought, so it counts as paid. The planner fills free capacity
first and only then spends your budget, cheapest first.

```bash
pip install "free-gpu-swarm[train] @ git+https://github.com/neeland/free-gpu-swarm"
gpu-swarm setup          # walks you through HF, W&B and every free provider, one at a time
gpu-swarm avail          # what you can use right now
```

`gpu-swarm setup` is a checklist plus a wizard. For each provider it shows the three or four steps
involved, opens the sign-up page, installs the CLI, and runs the provider's own login or takes
an API key with hidden input. Keys go into a 0600 file and are never printed.

## Training across machines that can't see each other

Normal data parallelism synchronises gradients on every step, so it can't work across a Kaggle
kernel and a Colab VM on different continents. free-gpu-swarm uses **DiLoCo**
([Douillard et al., 2023](https://arxiv.org/abs/2311.08105)). Each worker trains on its own for
about half an hour, then sends a *pseudo-gradient* (where it started minus where it ended). An outer
optimizer merges those. That's roughly 500× less communication, which is little enough to travel as a git
commit.

The Hub repo is the parameter server. A merge is a `create_commit` with `parent_commit` set, which
works as compare-and-swap: if two workers race, one wins and the other re-reads and redoes its
merge. There's no barrier. Workers join and leave whenever their sessions allow, slow GPUs count
for less, stale updates are discounted, and every worker does a last sync ten minutes before its
provider would kill it. W&B puts every worker on one dashboard.

## The bug CI found

The first time the test suite ran on GitHub's 2-CPU Ubuntu runners, the three-worker convergence
test failed on every Python version, while macOS passed. Instrumenting the merge history inside a
`--cpus=2` container showed what was going on. On a small machine the three worker threads fell into
**strict rotation**, so every merge was exactly two versions stale, and the shared model *diverged*:
loss fell only 1.9× instead of the usual few hundred.

This isn't just a test artefact. Workers of similar speed settle into exactly this pattern in real
use. Liu, Douillard et al. describe it in
[*Asynchronous Local-SGD Training for Language Modeling*](https://arxiv.org/abs/2401.09135):
applying Nesterov momentum once per incoming pseudo-gradient, when several arrive at about the same
time, amplifies the step, and lowering the learning rate doesn't fix it. Their fix, **Delayed
Nesterov**, takes plain steps on each pseudo-gradient and folds them into the momentum only once
every N merges.

That's now the default, with N set to the number of active workers, so a single worker gets
exactly the classic update. On a toy problem that reproduces the rotation, classic per-merge
Nesterov diverges for 3, 8 and 16 workers and Delayed Nesterov converges for all three. On the
2-CPU runner the real test went from 1.9× to 300–500×. Swarms created with the old optimizer keep
using it, so nothing changes under a running job.

## One pool for any machine

Some GPU sources have an API that free-gpu-swarm can drive: Kaggle, Colab, Lightning, HF Jobs,
Modal, RunPod, Vast.ai, SSH hosts, and every cloud
[SkyPilot](https://docs.skypilot.co) reaches (AWS, GCP, Azure, Lambda, Nebius, Kubernetes, Slurm
and more). Many don't. For those, a **pool** turns the model around. Instead of pushing work onto
a machine, each machine runs one agent that *pulls* work:

```bash
gpu-swarm pool create you/pool
gpu-swarm pool submit you/pool -- launch -m gpu_swarm.examples.tiny_lm --target you/run
gpu-swarm pool up you/pool --on kaggle,lightning,ssh --max-hours 3     # machines gpu-swarm can start
gpu-swarm pool join you/pool --notebook                                 # paste this anywhere else
```

The agent only needs outbound HTTPS, so a SageMaker Studio Lab terminal, a Salad container or a
university HPC node joins the same run as everything else. A task with `--replicas all` runs on
every matching agent, including ones that join later. A task can also ask for a minimum GPU count,
VRAM, GPU family or price. Closing a task stops it everywhere at the next heartbeat, and `drain`
sends every agent home so nothing keeps billing.

It isn't only for training. `gpu-swarm map` spreads any list of items, such as images to turn into
meshes or prompts to score, over the same machines through a lease-based work queue on the Hub.

## An open map of GPU compute

To answer "where can I actually get a GPU?", the project keeps an open catalog of 38 sources:
free tiers, credits, marketplaces, clouds and your own hardware. For each one it records what it
offers, what's free, and how it connects. It's released under CC0 as
[`gpu-sources.json`](https://github.com/neeland/free-gpu-swarm/blob/main/data/gpu-sources.json),
with a JSON Schema. It separates *GPUs on offer* from *GPUs you get for free*, because Colab
"having H100s" and Colab giving you a free T4 are different facts. Every entry carries a `verified` date
or an honest `null`.

The [explorer](https://github.com/neeland/free-gpu-swarm/tree/main/site) shows each source as a
ball. You can filter by kind, route or GPU family and watch the balls move, and switch between six
views: clusters, an orbit around your pool, a constellation of sources between the GPUs they offer,
a free-to-paid spectrum, a source-by-GPU matrix, and an accessible table.

![Orbit view: rings for how each source connects to your pool](assets/explorer-orbit.png)

![Constellation: sources sit between the GPU families they offer; green links are free](assets/explorer-constellation.png)

![Spectrum: from costs-you-nothing to costs-money, by best GPU tier](assets/explorer-spectrum.png)

Click any ball and you get the exact command that connects it. Every view and filter is saved in
the URL, so you can share a slice, for example
`#view=constellation&gpu=H100,H200&free=1`.

## What's rough

- **The paid backends are new.** The RunPod, Vast.ai, Modal and SkyPilot request builders follow
  each provider's current API docs and are tested against mocks, but haven't yet run against many
  real accounts. Start with a small `--budget-usd` and please report anything odd. A machine left
  running is our top-priority bug.
- **Every heartbeat is a Hub commit.** With dozens of agents, raise `--heartbeat` to a few minutes.
- **Sync cost grows with the model.** Each sync uploads fp32 weights and momentum (about
  8 bytes per parameter). Up to roughly 1B parameters that's fine; beyond it, sync less often.
- **Free tiers are gifts.** Each provider has terms of service. The project won't help anyone get
  around quotas, use several accounts, or mine crypto.

## Try it, and help

```bash
gpu-swarm setup --check     # what's set up
gpu-swarm launch -m gpu_swarm.examples.tiny_lm --target file:///tmp/smoke --max-steps 4 \
  --micro-batch 1 --global-batch 1 --seq-len 64 --sync-steps 2 --shuffle-buffer 50 --wandb-project ""
```

The most useful contributions right now:

1. **Catalog corrections.** Quotas change often. The issue form asks for the provider's page as the source.
2. **Reports from real paid runs**, good or bad.
3. **New backends.** Each one is about 100 lines: `avail`, `option`, `acquire`, plus three
   ways of making sure the machine stops.

Code, data and issues: **[github.com/neeland/free-gpu-swarm](https://github.com/neeland/free-gpu-swarm)**.
