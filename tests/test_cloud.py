import ast
import base64
import json

from gpu_swarm import cloud, compute
from gpu_swarm.catalog import SOURCES


def test_train_src_makes_valid_pep508_specs(tmp_path):
    assert compute._train_src("git+https://github.com/x/gpu-swarm") == "gpu-swarm[train] @ git+https://github.com/x/gpu-swarm"
    assert compute._train_src("gpu-swarm") == "gpu-swarm[train]"
    assert compute._train_src("gpu-swarm[train]==0.2") == "gpu-swarm[train]==0.2"
    assert compute._train_src(str(tmp_path)) == f"gpu-swarm[train] @ file://{tmp_path}"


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
    assert "hf_secret" not in src and "timeout=86400" in src and "gpu-swarm[train] @ git+" in src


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
