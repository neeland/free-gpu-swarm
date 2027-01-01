"""Continue-pretrain SmolLM2-135M on raw FineWeb, split across every free GPU you can get.

Run the same command on Kaggle, Colab, Lightning, Paperspace (and your laptop)
at the same time; each one becomes a swarm worker:

    gpu-swarm launch -m gpu_swarm.examples.tiny_lm --target you/smollm-fineweb-swarm

FineWeb is web text that has been filtered but not cleaned up: boilerplate,
spam, broken encodings and odd languages are still in there.
"""

from __future__ import annotations

import argparse
import os
import time


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, help="HF repo id for the shared model, or file:///dir")
    p.add_argument("--wandb-project", default="gpu-swarm")
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--micro-batch", type=int, default=8, help="sequences per GPU per forward pass")
    p.add_argument("--global-batch", type=int, default=32, help="sequences per optimizer step on this worker")
    p.add_argument("--lr", type=float, default=3e-4, help="inner AdamW learning rate")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--sync-minutes", type=float, default=30)
    p.add_argument("--sync-steps", type=int, default=None)
    p.add_argument("--outer-lr", type=float, default=0.7)
    p.add_argument("--outer-momentum", type=float, default=0.9)
    p.add_argument("--max-tokens", type=int, default=None, help="global token goal for the whole swarm")
    p.add_argument("--budget-hours", type=float, default=None, help="override this platform's session budget")
    p.add_argument("--max-steps", type=int, default=None, help="local step cap (smoke tests)")
    p.add_argument("--precision", default="auto", choices=["auto", "no", "fp16", "bf16"])
    p.add_argument("--shuffle-buffer", type=int, default=10_000, help="streaming shuffle buffer (docs)")
    p.add_argument("--min-chars", type=int, default=200, help="drop documents shorter than this")
    p.add_argument("--seed", type=int, default=42,
                   help="dataset shuffle seed; the same seed on every worker makes shards disjoint")
    return p.parse_args(argv)


def pick_precision(choice: str) -> str:
    import torch

    if choice != "auto":
        return choice
    if not torch.cuda.is_available():
        return "no"
    major = torch.cuda.get_device_capability()[0]
    return "bf16" if major >= 8 else "fp16" if major >= 7 else "no"  # Maxwell/Pascal: fp32


def token_blocks(ds, tok, seq_len, min_chars):
    buf = []
    for ex in ds:
        text = ex.get("text") or ""
        if len(text) < min_chars:
            continue
        buf.extend(tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
        while len(buf) >= seq_len:
            yield buf[:seq_len]
            buf = buf[seq_len:]


def main(argv=None):
    a = parse(argv)

    import torch
    from accelerate import Accelerator, PartialState
    from datasets import load_dataset
    from datasets.distributed import split_dataset_by_node
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_constant_schedule_with_warmup

    from gpu_swarm import Swarm, SwarmConfig

    state = PartialState()
    world = state.num_processes
    per_pass = a.micro_batch * world
    if a.global_batch % per_pass:
        raise SystemExit(f"--global-batch {a.global_batch} must be a multiple of micro-batch x GPUs = {per_pass}")
    accum = a.global_batch // per_pass
    acc = Accelerator(mixed_precision=pick_precision(a.precision), gradient_accumulation_steps=accum)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)

    swarm = Swarm(SwarmConfig(
        target=a.target, wandb_project=a.wandb_project,
        sync_every_s=a.sync_minutes * 60, sync_every_steps=a.sync_steps,
        budget_s=a.budget_hours * 3600 if a.budget_hours else None,
        outer_lr=a.outer_lr, outer_momentum=a.outer_momentum, max_tokens=a.max_tokens,
    ), hparams=vars(a) | {"world": world, "accum": accum, "precision": acc.mixed_precision})
    info = swarm.join(model, tok)  # loads global weights (or seeds the swarm with ours)
    if info.done:
        acc.print("swarm is done/stopped; nothing to do")
        swarm.leave(model)
        return

    # Shard the data stream across every worker session AND every local GPU.
    # The shuffle seed is fixed so every worker sees the same stream order and
    # split_dataset_by_node returns disjoint slices (no duplicated tokens).
    ds = load_dataset(a.dataset, a.dataset_config, split="train", streaming=True)
    ds = ds.shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)
    if os.environ.get("GPU_SWARM_GPU_BASE") is not None:
        # The fleet assigns each session a contiguous block of global GPU indices.
        global_rank = int(os.environ["GPU_SWARM_GPU_BASE"]) + acc.process_index
        global_world = max(1, int(os.environ.get("GPU_SWARM_GPU_COUNT", info.shard_count * world)))
    else:
        global_rank = info.shard * world + acc.process_index
        global_world = max(1, info.shard_count) * world
    ds = split_dataset_by_node(ds, rank=global_rank, world_size=global_world)
    blocks = token_blocks(ds, tok, a.seq_len, a.min_chars)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = get_constant_schedule_with_warmup(opt, a.warmup)
    model, opt = acc.prepare(model, opt)
    raw = acc.unwrap_model(model)

    acc.print(f"worker {swarm.name}: {world} GPU(s), accum {accum}, precision {acc.mixed_precision}, "
              f"shard {info.shard}/{info.shard_count} (global rank {global_rank}/{global_world}), "
              f"joined at v{info.version} ({info.tokens:,} global tokens)")
    step, t0 = 0, time.time()
    model.train()
    while a.max_steps is None or step < a.max_steps:
        losses = []
        for _ in range(accum):
            x = torch.tensor([next(blocks) for _ in range(a.micro_batch)], device=acc.device)
            with acc.accumulate(model):
                loss = model(input_ids=x, labels=x).loss
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        sched.step()
        step += 1
        tokens = a.micro_batch * a.seq_len * accum  # this rank; Swarm sums across ranks
        loss_v = sum(losses) / len(losses)
        if step % 10 == 0:
            swarm.log({"train/loss": loss_v, "train/lr": sched.get_last_lr()[0], "train/local_step": step,
                       "train/tok_per_s": tokens * world * step / (time.time() - t0)})
        if swarm.tick(raw, tokens=tokens, loss=loss_v):
            break
    swarm.leave(raw)
    acc.print(f"worker {swarm.name} done after {step} steps: {swarm.stopped_reason or 'max steps'}")


if __name__ == "__main__":
    main()
    # pyarrow's static destructors can deadlock at exit after HF streaming (seen on macOS). The
    # final sync is already committed, so exit hard instead of hanging (and billing) forever.
    import os
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
