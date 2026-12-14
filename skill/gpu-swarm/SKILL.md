---
name: gpu-swarm
description: Split one training run across several free GPU tiers at once (Kaggle 2xT4, Colab T4, Lightning AI T4/A10G, Paperspace M4000, plus HF ZeroGPU for eval) using async DiLoCo, with the Hugging Face Hub as the shared parameter server and Weights & Biases for tracking. Use when the user wants to train on free/borrowed GPUs, combine GPUs from different providers, run a training job that outlives a 12-hour notebook session, or launch, watch or stop workers in a gpu-swarm run.
---

# gpu-swarm

Free GPU tiers can't reach each other over the network (no SSH, no inbound
ports), so they can't run normal DDP together. gpu-swarm uses **asynchronous
DiLoCo** instead. Every session is an independent *worker*:

1. **join**: download the global weights from an HF Hub model repo.
2. **inner loop**: train locally (AdamW, all GPUs on that machine via accelerate) for `--sync-minutes`.
3. **sync**: pseudo-gradient `Δ = θ_base − θ_local` → outer Nesterov step on the *newest* global,
   weighted by tokens contributed, number of active workers and staleness → commit with
   `parent_commit` (compare-and-swap). If another worker committed first, re-read and redo the merge.
4. Repeat until about 10 minutes before the platform's session limit, then do a final sync and exit.

Workers can join and leave at any time and run at different speeds. Losing a session only loses
the work done since its last sync. Each W&B run is one worker session, and all runs share
`group=<repo name>` with x-axis `swarm/global_tokens`.

## Requirements (bare minimum)
- `HF_TOKEN` with **write** scope, `WANDB_API_KEY`. Set them in each platform's secret store
  (`gpu-swarm doctor` prints where). Never paste keys into notebooks that get committed or published.
- The shared repo is created private on first join.

## Workflow for Claude

1. **Check locally**: `gpu-swarm doctor`. Fix any missing secrets or extras first.
2. **Adapt the training script**, or use the built-in `gpu_swarm.examples.tiny_lm`. The
   integration needs only 4 calls (see `references/api.md`):
   `swarm.join(model, tok)` before `acc.prepare`, `swarm.tick(raw_model, tokens, loss)` once per
   optimizer step on **every rank**, `swarm.log({...})`, and `swarm.leave(raw_model)`. Pass the
   *unwrapped* model (not DDP-wrapped, not `torch.compile`d).
3. **Smoke test on CPU** against a local store before using any GPU quota:
   `gpu-swarm launch -m gpu_swarm.examples.tiny_lm --target file:///tmp/swarm-smoke --max-steps 4 --micro-batch 1 --global-batch 1 --seq-len 64 --sync-steps 2 --wandb-project ""`
   then `gpu-swarm status file:///tmp/swarm-smoke`.
4. **Launch workers**, all with the same `--target user/repo`:
   - Kaggle (headless, from the terminal): `gpu-swarm kaggle --slug <kaggle-user>/swarm-worker -- --target user/repo`.
     The first time, the user must attach the secrets and choose *GPU T4 x2* in the Kaggle UI.
   - Lightning: `gpu-swarm lightning --machine T4 -- --target user/repo` (needs `lightning login`).
   - Colab / Paperspace: the user opens `notebooks/swarm_worker.ipynb` and runs it. Claude can't click
     "Run all" for them unless it has a browser tool and permission to use it.
   - Local GPU: `gpu-swarm launch -m gpu_swarm.examples.tiny_lm --target user/repo`.
5. **Monitor**: `gpu-swarm status user/repo` (workers, merges, staleness, loss), plus the W&B group.
6. **Stop all workers**: `gpu-swarm stop user/repo`. Each worker exits at its next sync.
   `gpu-swarm resume` clears the flag.
7. **Look at the model**: deploy `spaces/zerogpu_eval/` as a Gradio Space on ZeroGPU with
   `SWARM_REPO=user/repo`. ZeroGPU is for inference only and can't train.

## Choosing settings
- `--sync-minutes`: 30 by default. Shorter means less staleness but more Hub traffic, since each sync
  uploads the fp32 weights and momentum (about 1.1 GB for 135M params). Keep `params × 8 bytes` well
  under what the session can upload in about a minute.
- `--global-batch` is **per worker**. Each worker scales accumulation to fit its GPU count, so a
  2xT4 Kaggle worker and a 1xT4 Colab worker take steps of the same size.
- `--outer-lr 0.7 --outer-momentum 0.9` are the DiLoCo defaults. With 4 or more workers merging
  often, if loss spikes after merges, lower momentum to 0.5 (async Nesterov is the fragile part).
- `--max-tokens`: a token goal for the whole swarm. Workers stop once the global count passes it.
- Precision is picked per GPU (bf16 on Ampere and newer, fp16 on T4, fp32 on Maxwell/M4000). The
  global weights are always fp32, so mixing GPUs is fine.

## Platform cheat-sheet
See `references/platforms.md` for quotas, limits and gotchas.

## Failure modes to check first
- `merge failed: too many concurrent commits`: too many workers syncing too often. Raise `--sync-minutes`.
- 401/403 on commit: the HF token is read-only.
- A worker's W&B loss jumps right after a sync: it pulled other workers' progress. That's expected.
  Persistent divergence means the outer LR or momentum is too high.
- A Kaggle kernel with no internet: the account isn't phone-verified.
