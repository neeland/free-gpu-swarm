# Contributing

Thanks for helping. Small, focused pull requests are easiest to review.

## Set up

```bash
git clone https://github.com/neeland/free-gpu-swarm && cd free-gpu-swarm
uv sync --extra dev          # or: pip install -e ".[dev]"
uvx ruff check . && uv run pytest -q
```

The tests need no GPU, no network and no accounts: stores run on `file:///` directories and
provider APIs are mocked.

## Ground rules

1. **Free by default.** Nothing that costs money may start without `--allow-paid`, and paid plans must
   stay inside `--budget-usd`. A Colab GPU other than T4 counts as paid (it spends compute units).
2. **Never leave a machine running.** Every backend needs three stops: a provider-side cap (max runtime,
   `stopAt`, `--down` ...), a local watchdog, and a `finally` that deletes the machine.
3. **Secrets stay secret.** Pass them as provider secrets, env vars or stdin, never on a command line that
   gets logged. Redact them from every log line. Never print them.
4. **Outbound only.** Workers and agents talk to the Hub over HTTPS. Don't add anything that needs
   inbound ports.

## Adding a backend

Subclass `compute.Backend` (see `cloud.py` for compact examples), implement `avail`, `option` and
`acquire`, then call `compute.register(MyBackend())`. Add a test that checks the request it builds
(cap, teardown, no secrets in logs), plus an entry in `catalog.py`.

## Updating the catalog

Quotas and prices change often. Edit `catalog.py`, cite the provider page in the PR, set
`verified` to today's date, and regenerate the open data file:

```bash
python -m gpu_swarm.catalog --write      # writes data/gpu-sources.json
```

## Terms of service

Free tiers are generous gifts from their providers. Contributions must not help anyone get around a
provider's limits or terms (multiple accounts, quota evasion, crypto mining and so on).
