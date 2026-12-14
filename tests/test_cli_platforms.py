import json

from gpu_swarm import platforms
from gpu_swarm.cli import main
from gpu_swarm.launchers.kaggle import build


def test_detect():
    assert platforms.detect({"KAGGLE_KERNEL_RUN_TYPE": "Batch"}) == "kaggle"
    assert platforms.detect({"COLAB_RELEASE_TAG": "x"}) == "colab"
    assert platforms.detect({"LIGHTNING_CLOUDSPACE_ID": "x"}) == "lightning"
    assert platforms.detect({"SPACE_ID": "u/s"}) == "hf_space"
    assert platforms.detect({"PAPERSPACE_FQDN": "x"}) == "paperspace"
    assert platforms.detect({}) == "local"
    assert not platforms.spec("hf_space").can_train


def test_kaggle_kernel_build(tmp_path):
    class A:
        slug, src, script, machine_shape = "me/worker", "git+https://x/y", None, "NvidiaTeslaT4"
        args = ["--target", "me/repo"]
    build(A, tmp_path)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] and meta["enable_internet"] and meta["is_private"]
    run = (tmp_path / "run.py").read_text()
    compile(run, "run.py", "exec")
    assert "gpu_swarm.examples.tiny_lm" in run and "'--target', 'me/repo'" in run


def test_status_and_stop_on_local_store(tmp_path, capsys):
    import torch
    from gpu_swarm import Swarm, SwarmConfig
    target = f"file://{tmp_path}/s"
    Swarm(SwarmConfig(target=target, wandb_project=None)).join(torch.nn.Linear(2, 1))
    for argv, rc in ((["status", target], 0), (["stop", target], 0)):
        try:
            main(argv)
        except SystemExit as e:
            assert e.code == rc
    from gpu_swarm import LocalStore
    assert LocalStore(f"{tmp_path}/s").read().state["stop"] is True
    assert "local" in capsys.readouterr().out
