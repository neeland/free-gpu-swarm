import sys
import threading
import time

import pytest

from gpu_swarm import pool
from gpu_swarm.cli import main

PY = sys.executable


def agent(target, name, **kw):
    kw.setdefault("heartbeat_s", 0.5)
    kw.setdefault("poll_s", 0.1)
    kw.setdefault("idle_exit_s", 1.5)
    kw.setdefault("log", lambda *_: None)
    return pool.Agent(target, name=name, **kw)


def run_agents(agents):
    stats = {}

    def go(a):
        stats[a.name] = a.loop()

    ts = [threading.Thread(target=go, args=(a,)) for a in agents]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    return stats


def test_replicas_all_runs_once_on_every_agent(tmp_path):
    target = f"file://{tmp_path}/pool"
    out = tmp_path / "out"
    out.mkdir()
    pool.create(target)
    tid = pool.submit(target, shell=f"echo hi > {out}/{{agent}}.txt", require={"cpu_ok": True})
    stats = run_agents([agent(target, f"a{i}") for i in range(3)])
    assert sorted(p.name for p in out.iterdir()) == ["a0.txt", "a1.txt", "a2.txt"]
    st = pool.read(target)
    assert {n: r["status"] for n, r in st["tasks"][tid]["runs"].items()} == {f"a{i}": "done" for i in range(3)}
    assert all(s == {"done": 1, "failed": 0} for s in stats.values())
    assert all(a["status"] == "left" for a in st["agents"].values())


def test_replicas_n_runs_on_n_agents_only(tmp_path):
    target = f"file://{tmp_path}/pool"
    count = tmp_path / "count"
    count.mkdir()
    pool.submit(target, shell=f"touch {count}/{{agent}}; sleep 1", replicas=1, require={"cpu_ok": True})
    run_agents([agent(target, f"a{i}") for i in range(3)])
    assert len(list(count.iterdir())) == 1


def test_requirements_keep_cpu_agents_off_gpu_tasks(tmp_path):
    target = f"file://{tmp_path}/pool"
    tid = pool.submit(target, shell="true")  # default: needs a GPU
    a = agent(target, "cpu-box")
    a.meta["gpu_count"] = 0
    run_agents([a])
    assert pool.read(target)["tasks"][tid]["runs"] == {}
    ok, why = pool.matches({"gpu_count": 2, "gpus": ["NVIDIA A100"], "mem_gb": [80]},
                           {"min_gpus": 2, "gpu_names": ["A100", "H100"], "min_mem_gb": 40})
    assert ok, why
    assert not pool.matches({"gpu_count": 1, "gpus": ["T4"], "mem_gb": [15]}, {"min_mem_gb": 40})[0]


def test_dead_agent_frees_its_replica(tmp_path):
    target = f"file://{tmp_path}/pool"
    marker = tmp_path / "ran"
    tid = pool.submit(target, shell=f"touch {marker}", replicas=1, require={"cpu_ok": True})

    def ghost(st):
        st["agents"]["ghost"] = {"status": "busy", "task": tid, "last_seen": time.time() - 3600,
                                 "heartbeat_s": 60, "gpu_count": 0}
        st["tasks"][tid]["runs"]["ghost"] = {"status": "running", "started_at": time.time() - 3600, "attempts": 1}
        return True

    pool._cas(pool._store(target), ghost)
    run_agents([agent(target, "alive")])
    assert marker.exists()
    assert pool.prune(target) == 1
    st = pool.read(target)
    assert st["agents"]["ghost"]["status"] == "left"
    assert st["tasks"][tid]["runs"]["ghost"]["status"] == "failed"


def test_closing_a_task_stops_the_running_process(tmp_path):
    target = f"file://{tmp_path}/pool"
    tid = pool.submit(target, shell="sleep 60", require={"cpu_ok": True})
    a = agent(target, "worker", idle_exit_s=0.5)
    t = threading.Thread(target=a.loop)
    t0 = time.time()
    t.start()
    while pool.read(target)["tasks"][tid]["runs"].get("worker", {}).get("status") != "running":
        time.sleep(0.1)
    pool.close(target, tid)
    t.join(30)
    assert not t.is_alive() and time.time() - t0 < 20
    run = pool.read(target)["tasks"][tid]["runs"]["worker"]
    assert run["status"] == "failed" and "closed" in run.get("error", "")


def test_drain_makes_agents_leave(tmp_path):
    target = f"file://{tmp_path}/pool"
    pool.create(target)
    pool.set_drain(target, True)
    a = agent(target, "w", idle_exit_s=None)
    run_agents([a])
    assert pool.read(target)["agents"]["w"]["left_reason"] == "pool is draining"


def test_cli_submit_options_after_target_and_status(tmp_path, capsys):
    target = f"file://{tmp_path}/pool"
    with pytest.raises(SystemExit) as e:
        main(["pool", "submit", target, "--replicas", "2", "--min-gpus", "1", "--name", "train",
              "--", "launch", "-m", "x", "--target", "{pool}"])
    assert e.value.code == 0
    t = pool.read(target)["tasks"]["train"]
    assert t["replicas"] == 2 and t["require"] == {"min_gpus": 1} and t["args"][:2] == ["launch", "-m"]
    with pytest.raises(SystemExit):
        main(["pool", "status", target])
    assert "train" in capsys.readouterr().out


def test_join_snippet_uses_valid_pip_spec():
    s = pool.join_snippet("me/pool", "git+https://github.com/neeland/free-gpu-swarm")
    assert '"free-gpu-swarm[train] @ git+https://github.com/neeland/free-gpu-swarm"' in s
    assert "gpu-swarm agent --pool me/pool" in s
