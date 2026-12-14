import sys
import threading
import time

from gpu_swarm import jobs
from gpu_swarm.compute import bootstrap_script
from gpu_swarm.store import open_store

PY = sys.executable


def state(target):
    return open_store(target, state_file=jobs.QUEUE_FILE).read().state


def test_files_and_args_are_processed_once_across_concurrent_workers(tmp_path):
    target = f"file://{tmp_path}/job"
    inputs = []
    for i in range(12):
        p = tmp_path / f"img{i}.txt"
        p.write_text(f"image {i}")
        inputs.append(str(p))
    cmd = (f"{PY} -c \"import sys,pathlib; t=pathlib.Path(sys.argv[1]).read_text(); "
           f"pathlib.Path(sys.argv[2],'mesh.obj').write_text(t.upper())\" {{input}} {{out}}")
    r = jobs.create(target, cmd, inputs=inputs, lease_s=60)
    assert r["added"] == 12
    assert jobs.create(target, cmd, inputs=inputs[:3])["added"] == 0  # idempotent

    stats = {}
    def work(n):
        stats[n] = jobs.Worker(target, name=f"w{n}", log=lambda *_: None).loop()
    ts = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]

    st = state(target)
    assert jobs.summary(st)["done"] == 12
    assert sum(s["done"] for s in stats.values()) == 12  # no item ran twice
    assert all(it["attempts"] == 1 for it in st["items"].values())
    out = tmp_path / "job" / "tree" / "outputs" / "img7" / "mesh.obj"
    assert out.read_text() == "IMAGE 7"


def test_dead_worker_lease_expires_and_item_is_redone(tmp_path):
    target = f"file://{tmp_path}/job"
    jobs.create(target, f"{PY} -c \"open('{{out}}/r.txt','w').write('{{arg_n}}')\"", items=[{"id": "a", "n": 1}],
                lease_s=1)
    dead = jobs.Worker(target, name="dead", log=lambda *_: None)
    claimed, _ = dead.claim()          # claims and then "dies" without finishing
    assert [i for i, _ in claimed] == ["a"]
    assert jobs.summary(state(target))["running"] == 1
    time.sleep(1.2)
    assert jobs.summary(state(target))["expired"] == 1
    stats = jobs.Worker(target, name="alive", log=lambda *_: None).loop()
    st = state(target)
    assert stats["done"] == 1 and st["items"]["a"]["status"] == "done" and st["items"]["a"]["worker"] == "alive"
    assert st["items"]["a"]["attempts"] == 2
    assert (tmp_path / "job" / "tree" / "outputs" / "a" / "r.txt").read_text() == "1"


def test_failing_item_retries_then_fails_and_can_be_requeued(tmp_path):
    target = f"file://{tmp_path}/job"
    jobs.create(target, f"{PY} -c \"import sys; sys.exit('boom {{id}}')\"", items=[{"id": "bad"}], max_attempts=2)
    stats = jobs.Worker(target, name="w", log=lambda *_: None).loop()
    st = state(target)
    assert stats["failed"] == 2 and st["items"]["bad"]["status"] == "failed"
    assert "boom bad" in st["items"]["bad"]["error"]
    assert jobs.requeue(target) == 1 and state(target)["items"]["bad"]["status"] == "pending"


def test_budget_releases_unstarted_claims(tmp_path):
    target = f"file://{tmp_path}/job"
    jobs.create(target, "true", items=[{"id": f"i{k}"} for k in range(3)])
    w = jobs.Worker(target, name="w", batch=3, log=lambda *_: None)
    w.claim()
    w._release("i2")
    st = state(target)
    assert st["items"]["i2"]["status"] == "pending" and st["items"]["i2"]["attempts"] == 0


def test_bootstrap_script_compiles_and_caps_budget():
    s = bootstrap_script(["map", "work", "me/job"], max_hours=2, src="git+https://x/y")
    compile(s, "b.py", "exec")
    assert 'os.environ["GPU_SWARM_BUDGET_S"] = \'6600\'' in s and "'map', 'work', 'me/job'" in s
