# Security

## Reporting

Please report vulnerabilities privately through
[GitHub security advisories](https://github.com/neeland/free-gpu-swarm/security/advisories/new),
not public issues. We aim to reply within a week.

## What gpu-swarm does with your credentials

- Tokens are read from the environment, the platform's secret store (Kaggle Secrets, Colab userdata),
  `./.env`, `~/.config/gpu-swarm/env` (written by `gpu-swarm setup` with 0600 permissions), or the
  provider's own credential files. They are never printed, and every log line gpu-swarm prints or
  uploads is redacted.
- Remote machines receive secrets as provider secrets (HF Jobs, SkyPilot `--secret`, Modal secrets),
  pod/instance environment variables (RunPod, Vast.ai), over SSH stdin, or embedded in a **private**
  Kaggle kernel when Kaggle has no API to attach one. Anyone with access to those provider accounts can
  read them, so use tokens scoped to what gpu-swarm needs (an HF token with write access to the swarm
  repos, not your org admin token).
- Swarm, queue and pool repos are created **private**. Anyone who can write to a pool repo can run
  commands on every agent in that pool. Treat pool write access like SSH access.

## Cost safety

Machines that bill are covered by a provider-side cap, a local watchdog and a `finally` teardown.
If you ever find a machine left running by gpu-swarm, please open an issue with the "Billing" box
ticked. We treat that as a high-priority bug.
