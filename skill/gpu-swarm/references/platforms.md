# Free GPU platforms: what each one is good for in a swarm

| Platform | GPU | Free quota | Session cap | gpu-swarm role | How to start a worker |
|---|---|---|---|---|---|
| Kaggle | 2× T4 16 GB | ~30 GPU-h/week | 12 h (budget 11.5 h) | **Main worker.** Both GPUs via accelerate DDP | `gpu-swarm kaggle --slug you/swarm-worker -- --target …` or the notebook |
| Google Colab | T4 16 GB | dynamic, not guaranteed | 12 h, ~90 min idle timeout | Worker | `notebooks/swarm_worker.ipynb` |
| Lightning AI | L40S / L4 / T4 | Pro org billing (or free ~15–22 cr/mo) | sleeps after 4 h idle (budget 3 h) | Worker (L40S/L4 use bf16) | `gpu-swarm acquire --on lightning --gpus lightning=L40S,L4,T4 -- ...` |
| Paperspace Gradient | Quadro M4000 8 GB | unlisted, often full | 6 h (budget 5.5 h) | Slow worker: fp32, use `--micro-batch 2` | notebook |
| HF ZeroGPU | RTX PRO 6000 48 GB | 5 min/day, 60 s per call | — | **Eval/demo only** | `spaces/zerogpu_eval` |

## Gotchas
- **Kaggle**: internet and GPU need a phone-verified account. Secrets have to be *attached* to each
  kernel in the UI (Add-ons → Secrets). Kernels pushed with the API keep that setting across
  versions. Choose "GPU T4 x2" in the UI or with `--machine-shape`. The weekly quota resets
  on Saturday (UTC).
- **Colab**: the free tier may hand you no GPU, or take it back partway through a session. The
  swarm handles that: you lose at most one sync interval. Keep the tab in the foreground.
- **Lightning**: Studios start on a free CPU, then you hot-swap to a GPU. `gpu-swarm lightning`
  stops the Studio when the worker exits so credits aren't wasted. Put secrets in the teamspace
  settings.
- **Paperspace**: free notebooks are public, so never type keys into cells. Use project secrets
  or `getpass`. The M4000 has no fast fp16, so the example falls back to fp32.
- **ZeroGPU**: the Space must be public on the free tier, and the account must be more than 30
  days old with a verified email. It can't train.

## Rough throughput, SmolLM2-135M at seq 512 (order of magnitude only)
2×T4 ≈ 2× one T4. An A10G ≈ 2–3× a T4. An M4000 ≈ 0.2× a T4. The merge weight is proportional
to tokens processed (capped at 1×), so slow workers still help without dragging the model around.

# Beyond the free tiers

`gpu-swarm catalog` lists every source gpu-swarm knows (38 at the time of writing) and its route.

| Backend | Reach | Provider-side cap | Teardown | Price signal |
|---|---|---|---|---|
| `vast` | Vast.ai marketplace | none, so the instance runs `vastai destroy instance $CONTAINER_ID` when the worker exits | local `vastai destroy` in `finally` | live `search offers`, cheapest first |
| `runpod` | RunPod community/secure cloud | `stopAt` + `restarts: NEVER, terminateOnExit` | `DELETE /v2/pods/{id}` in `finally` | live `/v2/catalog/gpus` |
| `modal` | Modal serverless GPUs | function `timeout` (max 24 h) | ephemeral app stops with `modal run` | static table from modal.com/pricing |
| `skypilot` | AWS, GCP, Azure, OCI, Lambda, Nebius, RunPod, Vast, Fluidstack, Cudo, Paperspace, Shadeform, Prime Intellect, Verda, Seeweb, IBM, SCP, vSphere, Kubernetes, Slurm | `--down` + remote `timeout` | `sky down -y` in `finally` | `sky gpus list -o json`, fallback table |
| `ssh` | your machines | remote `timeout` | ssh session ends | `usd=` in the hosts file |
| agent | anything with outbound HTTPS | the agent's `--max-hours` / session budget | agent exits on idle, drain or budget | `--usd-per-hour` |

## Gotchas
- **SkyPilot** infra names come from `sky check`; use those exact names in `--gpus skypilot=<infra>/GPU`.
- **Vast.ai** hosts vary: the backend filters to verified, reliability>0.98, CUDA>=12.1, 200 Mb/s down, and tries
  the three cheapest offers before moving to the next GPU type. Disk is billed from creation, GPU from `running`.
- **RunPod** defaults to COMMUNITY cloud; set `GPU_SWARM_RUNPOD_CLOUD=SECURE` for secure cloud and
  `GPU_SWARM_RUNPOD_IMAGE` to change the image.
- **Pools on the Hub**: each heartbeat and claim is a commit. With dozens of agents raise `--heartbeat`
  (e.g. 300) so the repo isn't rate limited; an agent counts as gone after ~3 missed heartbeats.
