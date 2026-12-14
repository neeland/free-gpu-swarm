# gpu-swarm

**Train one model on every free GPU you can get, all at once:** Kaggle's 2×T4, Colab's T4,
Lightning AI's T4/A10G and Paperspace's M4000, with Hugging Face ZeroGPU for sampling. Each
session pushes its progress to the Hugging Face Hub and W&B shows every worker on one dashboard.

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
pip install "gpu-swarm[train] @ git+https://github.com/neeland/gpu-swarm"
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

Limits and gotchas: [`skill/gpu-swarm/references/platforms.md`](skill/gpu-swarm/references/platforms.md).
Check each provider's terms of service before you use it: some free tiers limit how they may be used.

## Costs and limits, honestly

- Every sync uploads fp32 weights + momentum (≈ 8 bytes/param, about 1.1 GB for 135M). That is
  fine for models up to roughly 1B params on these connections. Beyond that, raise `--sync-minutes`.
- Async Nesterov can be unstable with many workers merging often. If loss spikes after merges,
  lower `--outer-momentum` to about 0.5.
- Inner optimizer state (AdamW moments) stays on each worker and is lost when its session ends.
  The next session re-warms it (`--warmup`), as in DiLoCo.

## Layout

```
src/gpu_swarm/swarm.py        async DiLoCo: join / tick / sync / leave, outer step, W&B
src/gpu_swarm/store.py        HF Hub + local stores with compare-and-swap commits
src/gpu_swarm/platforms.py    platform detection, session budgets, GPU info
src/gpu_swarm/secrets.py      Kaggle/Colab secret stores -> env
src/gpu_swarm/compute.py      avail / acquire backends: local, Kaggle, Colab, Lightning (+ ZeroGPU, Paperspace status)
src/gpu_swarm/jobs.py         map: Hub work queue with leases, retries, outputs
src/gpu_swarm/cli.py          doctor, avail, acquire, map, status, stop, resume, launch, kaggle, lightning
src/gpu_swarm/examples/       tiny_lm: SmolLM2-135M on FineWeb
notebooks/swarm_worker.ipynb  one notebook for Kaggle / Colab / Paperspace / Lightning
spaces/zerogpu_eval/          Gradio Space that samples the latest global model
skill/gpu-swarm/              Claude Code skill
tests/                        3 concurrent DiLoCo workers converge; queue: no double work, dead-worker requeue, retries
```

## License

MIT
