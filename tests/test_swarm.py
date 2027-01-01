import threading

import pytest
import torch

from gpu_swarm import LocalStore, Swarm, SwarmConfig, outer_step
from gpu_swarm.store import Conflict


def make_cfg(tmp_path, **kw):
    base = dict(target=f"file://{tmp_path}/swarm", wandb_project=None, sync_every_s=None,
                sync_every_steps=20, check_every=1, budget_s=None, retry_sleep_s=0.01)
    base.update(kw)
    return SwarmConfig(**base)


def toy_problem(seed=0):
    g = torch.Generator().manual_seed(seed)
    w_true = torch.randn(8, 1, generator=g)
    return w_true


def batch(w_true, gen, n=32):
    x = torch.randn(n, 8, generator=gen)
    return x, x @ w_true + 0.01 * torch.randn(n, 1, generator=gen)


def loss_of(model, w_true):
    x, y = batch(w_true, torch.Generator().manual_seed(999), 512)
    return torch.nn.functional.mse_loss(model(x), y).item()


def run_worker(cfg, w_true, seed, steps, results):
    torch.manual_seed(seed)
    model = torch.nn.Linear(8, 1)
    sw = Swarm(cfg)
    sw.join(model)
    opt = torch.optim.AdamW(model.parameters(), lr=0.03)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x, y = batch(w_true, gen)
        loss = torch.nn.functional.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sw.tick(model, tokens=len(x), loss=loss.item()):
            break
    sw.leave(model)
    results[sw.name] = sw


def test_store_compare_and_swap(tmp_path):
    s = LocalStore(str(tmp_path))
    snap = s.read()
    r1 = s.commit({"a": 1}, snap.rev)
    with pytest.raises(Conflict):
        s.commit({"a": 2}, snap.rev)  # stale parent
    assert s.read().state == {"a": 1} and s.read().rev == r1


def test_outer_step_k1_lr1_no_momentum_is_identity_of_local():
    theta = {"w": torch.tensor([1.0, 2.0])}
    local = {"w": torch.tensor([0.5, 3.0])}
    delta = {"w": theta["w"] - local["w"]}
    new, _ = outer_step(theta, None, delta, weight=1.0, lr=1.0, mu=0.0, nesterov=False)
    assert torch.allclose(new["w"], local["w"])


def test_single_worker_creates_and_trains(tmp_path):
    w_true = toy_problem()
    cfg = make_cfg(tmp_path)
    res = {}
    run_worker(cfg, w_true, seed=1, steps=200, results=res)
    st = LocalStore(f"{tmp_path}/swarm").read().state
    assert st["merges"] == 10 and st["version"] == 10
    assert st["tokens"] == 200 * 32
    fresh = torch.nn.Linear(8, 1)
    Swarm(make_cfg(tmp_path)).join(fresh)
    torch.manual_seed(1)
    assert loss_of(fresh, w_true) < loss_of(torch.nn.Linear(8, 1), w_true) / 20


def test_single_worker_with_plain_outer_step_equals_plain_training(tmp_path):
    """outer_lr=1, momentum=0, one worker: the swarm must be a no-op wrapper around AdamW."""
    w_true = toy_problem()
    run_worker(make_cfg(tmp_path, outer_lr=1.0, outer_momentum=0.0, nesterov=False), w_true, 1, 200, {})
    swarm_model = torch.nn.Linear(8, 1)
    Swarm(make_cfg(tmp_path)).join(swarm_model)

    torch.manual_seed(1)
    plain = torch.nn.Linear(8, 1)
    opt = torch.optim.AdamW(plain.parameters(), lr=0.03)
    gen = torch.Generator().manual_seed(1)
    for _ in range(200):
        x, y = batch(w_true, gen)
        loss = torch.nn.functional.mse_loss(plain(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for a, b in zip(swarm_model.parameters(), plain.parameters()):
        assert torch.allclose(a, b, atol=1e-5)


def test_three_concurrent_workers_converge_and_all_contribute(tmp_path):
    # How the threads interleave sets each merge's staleness. On a 2-CPU Linux runner they fall into strict
    # rotation (staleness 2 on every merge), which made classic per-merge Nesterov diverge (1.9x). Delayed
    # Nesterov gives 300-500x there; 600 steps and a 10x bar leave a wide margin on every interleaving seen.
    w_true = toy_problem()
    cfg = make_cfg(tmp_path)
    # seed the swarm first so all three join the same global model
    seed_model = torch.nn.Linear(8, 1)
    Swarm(cfg).join(seed_model)
    start_loss = loss_of(seed_model, w_true)

    res = {}
    threads = [threading.Thread(target=run_worker, args=(make_cfg(tmp_path, worker_name=f"w{i}"), w_true, i, 600, res))
               for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    st = LocalStore(f"{tmp_path}/swarm").read().state
    assert st["merges"] == 3 * 30
    assert {"w0", "w1", "w2"} <= set(st["workers"])
    assert all(st["workers"][f"w{i}"]["merges"] == 30 for i in range(3))
    final = torch.nn.Linear(8, 1)
    Swarm(make_cfg(tmp_path)).join(final)
    assert loss_of(final, w_true) < start_loss / 10


def test_max_tokens_stops_swarm(tmp_path):
    w_true = toy_problem()
    cfg = make_cfg(tmp_path, max_tokens=32 * 50)
    res = {}
    run_worker(cfg, w_true, seed=0, steps=1000, results=res)
    st = LocalStore(f"{tmp_path}/swarm").read().state
    assert st["done"] and st["tokens"] >= 32 * 50 and st["tokens"] < 32 * 1000
    assert next(iter(res.values())).stopped_reason == "swarm stop/done"


def test_budget_triggers_final_sync(tmp_path):
    t = [1000.0]
    w_true = toy_problem()
    cfg = make_cfg(tmp_path, budget_s=100, exit_margin_s=0, sync_every_steps=None, clock=lambda: t[0])
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 1)
    sw = Swarm(cfg)
    sw.join(model)
    gen = torch.Generator().manual_seed(0)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    steps = 0
    while True:
        x, y = batch(w_true, gen)
        loss = torch.nn.functional.mse_loss(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        steps += 1
        t[0] += 10
        if sw.tick(model, tokens=32):
            break
    sw.leave(model)
    st = LocalStore(f"{tmp_path}/swarm").read().state
    assert steps == 10 and st["merges"] == 1 and sw.stopped_reason == "session budget"


def test_delayed_nesterov_every_1_is_classic_nesterov():
    from gpu_swarm.swarm import delayed_nesterov_step

    theta = {"w": torch.tensor([1.0, -2.0])}
    mom = {"w": torch.tensor([0.3, 0.1])}
    delta = {"w": torch.tensor([0.5, 0.25])}
    a, ma = outer_step(theta, mom, delta, weight=0.7, lr=0.7, mu=0.9)
    b, mb, count, updated = delayed_nesterov_step(theta, mom, delta, weight=0.7, lr=0.7, mu=0.9, every=1, count=0)
    assert updated and count == 0
    assert torch.allclose(a["w"], b["w"]) and torch.allclose(ma["w"], mb["w"])


def test_delayed_nesterov_survives_lockstep_workers_that_break_classic_nesterov():
    """N workers reporting in strict rotation (staleness N-1 on every merge): the pattern CI found.

    Each pseudo-gradient is 10 local GD steps on |x - x*|^2 from the global the worker last pulled,
    merged with the real weight (1/N, discounted by staleness^0.5). Classic per-merge Nesterov diverges
    for 3..16 workers; Delayed Nesterov converges for all of them.
    """
    from gpu_swarm.swarm import delayed_nesterov_step

    def run(algo, n, rounds=300, inner=10, lr_in=0.1, lr=0.7, mu=0.9):
        target = torch.tensor([3.0, -1.0])
        theta = {"w": torch.zeros(2)}
        state, count, version = None, 0, 0
        base, base_v = [dict(theta) for _ in range(n)], [0] * n
        for _ in range(rounds):
            for i in range(n):
                x = base[i]["w"].clone()
                for _ in range(inner):
                    x = x - lr_in * 2 * (x - target)
                delta = {"w": base[i]["w"] - x}
                weight = 1 / n / (1 + version - base_v[i]) ** 0.5
                if algo == "classic":
                    theta, state = outer_step(theta, state, delta, weight, lr, mu)
                else:
                    theta, state, count, _ = delayed_nesterov_step(theta, state, delta, weight, lr, mu, n, count)
                version += 1
                base[i], base_v[i] = dict(theta), version
        return float(torch.norm(theta["w"] - target))

    for n in (3, 8, 16):
        assert run("delayed", n) < 1e-3, n
        assert run("classic", n) > 1.0, n
