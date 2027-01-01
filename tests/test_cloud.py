import ast
import base64
import json

from gpu_swarm import cloud, compute
from gpu_swarm.catalog import SOURCES


def test_train_src_makes_valid_pep508_specs(tmp_path):
    assert compute._train_src("git+https://github.com/x/gpu-swarm") == "free-gpu-swarm[train] @ git+https://github.com/x/gpu-swarm"
    assert compute._train_src("gpu-swarm") == "gpu-swarm[train]"
    assert compute._train_src("gpu-swarm[train]==0.2") == "gpu-swarm[train]==0.2"
    assert compute._train_src(str(tmp_path)) == f"free-gpu-swarm[train] @ file://{tmp_path}"


def test_new_backends_registered_and_paid_ones_need_allow_paid():
    for n in ("ssh", "vast", "runpod", "modal", "skypilot"):
        assert n in compute.BACKENDS and n in compute.PLAN_ORDER
    sts = {n: compute.Status(n, True, can_start="yes") for n in ("vast", "runpod")}
    p = compute.plan(["vast", "runpod"], statuses=sts)
    assert not p.allocations and all("paid" in s["reason"] for s in p.skipped)


def test_runpod_pod_is_capped_and_deleted(monkeypatch):
    rp = cloud.RunPod()
    monkeypatch.setenv("RUNPOD_API_KEY", "rk_secret")
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setattr(cloud.time, "sleep", lambda s: None)
    calls, statuses = [], iter(["PROVISIONING", "RUNNING", "EXITED"])

    def http(method, path, body=None, timeout=60):
        calls.append((method, path, body))
        if method == "POST":
            return 201, {"id": "pod1", "cost": 0.34}
        if method == "GET" and path == "/pods/pod1":
            return 200, {"status": next(statuses)}
        return 204, {}

    monkeypatch.setattr(rp, "_http", http)
    logs = []
    rc = rp.acquire(["map", "work", "me/job"], 1.0, ["NVIDIA GeForce RTX 4090"], logs.append)
    assert rc == 0
    body = calls[0][2]
    assert body["restarts"] == {"policy": "NEVER", "terminateOnExit": True} and body["stopAt"].endswith("Z")
    assert body["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1}
    script = base64.b64decode(body["env"]["GPU_SWARM_SCRIPT_B64"]).decode()
    assert "'map', 'work', 'me/job'" in script
    assert calls[-1][:2] == ("DELETE", "/pods/pod1")
    assert not any("hf_secret" in line or "rk_secret" in line for line in logs)


def test_skypilot_specs_and_command_keep_secrets_off_argv(monkeypatch):
    sp = cloud.SkyPilot()
    assert sp.parse("aws/us-east-1/H100:8@spot") == {"infra": "aws/us-east-1", "gpu": "H100", "count": 8, "spot": True}
    assert sp.parse("L4") == {"infra": None, "gpu": "L4", "count": 1, "spot": False}
    cmd = sp.launch_cmd("c1", "gcp/A100:2@spot", 2.0, "QUJD", ["HF_TOKEN"])
    s = " ".join(cmd)
    assert "--down" in cmd and "--use-spot" in cmd and cmd[cmd.index("--infra") + 1] == "gcp"
    assert cmd[cmd.index("--secret") + 1] == "HF_TOKEN" and "timeout 7200" in s
    assert cloud.SkyPilot.parse_check("Checking...\n  AWS: enabled\n  GCP: disabled\n  Kubernetes: enabled\n") == ["AWS", "Kubernetes"]
    assert cloud.SkyPilot.parse_check(json.dumps({"aws": {"enabled": True}, "gcp": {"enabled": False}})) == ["aws"]


def test_vast_onstart_self_destroys_and_fits():
    v = cloud.VastAI()
    s = v.onstart("QUJD" * 800)
    assert 'vastai destroy instance "$CONTAINER_ID"' in s and len(s) < 15000


def test_modal_app_is_valid_python_without_secret_values(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    src = cloud.Modal().app_source(["H100", "A100-80GB"], 30, "git+https://github.com/x/gpu-swarm")
    ast.parse(src)
    assert "hf_secret" not in src and "timeout=86400" in src and "free-gpu-swarm[train] @ git+" in src


def test_ssh_hosts_and_dry_run(monkeypatch, tmp_path):
    monkeypatch.setenv("GPU_SWARM_SSH_HOSTS", "me@box1 gpus=2,me@box2")
    hs = cloud.ssh_hosts()
    assert [h["host"] for h in hs] == ["me@box1", "me@box2"] and hs[0]["gpus"] == 2
    b = cloud.SSH()
    assert b.default_slots() == 2 and b.option("me@box1").gpus == 2
    logs = []
    assert b.acquire(["status", "x"], 1, None, logs.append, dry_run=True, slot=1) == 0
    assert "me@box2" in logs[0] and "timeout 3600" in logs[0]


def test_catalog_routes_point_at_real_backends():
    for s in SOURCES:
        kind, _, target = s.route.partition(":")
        assert kind in ("native", "skypilot", "agent"), s
        if kind == "native":
            assert target in compute.BACKENDS, s


def test_free_by_default_never_plans_or_falls_back_onto_paid_gpus():
    sts = {n: compute.Status(n, True, can_start="yes") for n in ("colab", "runpod", "vast")}
    p = compute.plan(["colab", "runpod", "vast"], statuses=sts)
    assert [(a.backend, a.accelerator, a.accelerators, a.paid) for a in p.allocations] == [("colab", "T4", ["T4"], False)]
    assert {s["backend"] for s in p.skipped} == {"runpod", "vast"}
    # asking for a paid Colab GPU without --allow-paid is refused, not silently billed
    p = compute.plan(["colab"], statuses=sts, accelerators_map={"colab": ["A100"]})
    assert not p.allocations and "only paid" in p.skipped[0]["reason"]
    # with --allow-paid and a budget, the compute units are priced and counted against it
    p = compute.plan(["colab"], statuses=sts, allow_paid=True, budget_usd=5, max_hours=1)
    a = p.allocations[0]
    assert a.accelerator == "A100" and a.paid and 0 < a.est_usd <= 5


def test_free_only_filters_acquire_targets():
    names, accs, dropped = compute.free_only(["kaggle", "colab", "runpod"], {"colab": ["A100", "T4"]})
    assert names == ["kaggle", "colab"] and accs["colab"] == ["T4"]
    assert any("runpod" in d for d in dropped) and any("A100" in d for d in dropped)


def test_allow_paid_env_default(monkeypatch):
    from gpu_swarm import cli

    assert not cli.allow_paid_default()
    monkeypatch.setenv("GPU_SWARM_ALLOW_PAID", "1")
    assert cli.allow_paid_default()


def test_setup_saves_secrets_0600_and_loader_reads_them(tmp_path, monkeypatch):
    import os
    import stat

    from gpu_swarm import onboard, secrets

    monkeypatch.setenv("GPU_SWARM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    p = secrets.save_secret("RUNPOD_API_KEY", "rk_one")
    secrets.save_secret("RUNPOD_API_KEY", "rk_two")
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600 and p.read_text().count("RUNPOD_API_KEY") == 1
    monkeypatch.delenv("RUNPOD_API_KEY")
    assert secrets.resolve_secret("RUNPOD_API_KEY") == "rk_two"
    # free by default; paid only on request
    assert all(s.tier != "paid" for s in onboard.select(None, paid=False))
    assert {s.key for s in onboard.select(None, paid=True)} >= {"modal", "vast", "runpod", "skypilot"}
    # a declined, key-based step asks for the key without echo and stores it
    step = next(s for s in onboard.STEPS if s.key == "runpod")
    monkeypatch.setattr(onboard, "check", lambda s: (True, "ok"))
    onboard.run_step(step, inp=lambda q: "n", secret_inp=lambda q: "rk_three", open_url=lambda u: None)
    assert secrets.resolve_secret("RUNPOD_API_KEY") == "rk_three"


def test_catalog_open_data_is_valid_and_in_sync():
    import json
    import re
    from pathlib import Path

    from gpu_swarm import catalog

    doc = catalog.document()
    on_disk = json.loads(Path(catalog.DATA_DIR, "gpu-sources.json").read_text())
    assert on_disk == doc, "run: python -m gpu_swarm.catalog --write"
    schema = json.loads(Path(catalog.DATA_DIR, "gpu-sources.schema.json").read_text())
    item = schema["properties"]["sources"]["items"]
    ids = [s["id"] for s in doc["sources"]]
    assert len(ids) == len(set(ids))
    for s in doc["sources"]:
        assert set(item["required"]) <= set(s) <= set(item["properties"])
        assert s["kind"] in item["properties"]["kind"]["enum"]
        assert re.fullmatch(item["properties"]["route"]["pattern"], s["route"])
        assert re.fullmatch(item["properties"]["id"]["pattern"], s["id"])
        assert s["verified"] is None or re.fullmatch(r"\d{4}-\d{2}-\d{2}", s["verified"])


def test_explorer_page_embeds_current_catalog():
    from gpu_swarm import catalog

    html = catalog.SITE.read_text(encoding="utf-8")
    assert catalog.site_data_block() in html, "run: python -m gpu_swarm.catalog --write --site"
    assert "d3@7" in html and 'data-view="table"' in html  # the accessible table view stays
