## What and why

## Checklist
- [ ] `uvx ruff check .` and `pytest -q` pass
- [ ] New or changed backend: provider-side cap + local watchdog + `finally` teardown, secrets redacted from logs
- [ ] Paid resources only start with `--allow-paid` and inside `--budget-usd`
- [ ] Catalog change: cites the provider page, `data/gpu-sources.json` regenerated (`python -m gpu_swarm.catalog --write`)
- [ ] CHANGELOG.md updated
