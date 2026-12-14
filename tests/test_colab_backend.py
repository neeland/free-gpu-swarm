"""Drive Colab.acquire against a fake `colab` CLI that runs cells locally as if it were the VM."""
import os
import stat
import sys

from gpu_swarm.compute import Colab

FAKE = r'''#!/bin/sh
# fake colab CLI: logs calls; `exec -f FILE` runs FILE with /content -> $FAKE_VM
echo "$@" >> "$FAKE_VM/calls"
case "$1" in
  new)  case "$*" in *"--gpu $FAKE_DENY"*) echo "HTTP 503"; exit 1;; esac; exit 0;;
  stop) exit 0;;
  exec) f=""; while [ $# -gt 0 ]; do [ "$1" = "-f" ] && f="$2"; shift; done
        sed "s#/content#$FAKE_VM#g" "$f" > "$f.local"
        exec PYTHON "$f.local";;
esac
'''


def test_colab_falls_back_runs_detached_polls_and_always_stops(tmp_path, monkeypatch):
    vm = tmp_path / "vm"
    vm.mkdir()
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    fake = bin_ / "colab"
    fake.write_text(FAKE.replace("PYTHON", sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_VM", str(vm))
    monkeypatch.setenv("FAKE_DENY", "H100")
    monkeypatch.setenv("HF_TOKEN", "hf_secretvalue")
    monkeypatch.setenv("PYTHONPATH", os.path.abspath("src"))
    monkeypatch.setenv("GPU_SWARM_SKIP_INSTALL", "1")

    lines = []
    rc = Colab().acquire(["doctor"], max_hours=0.05, accelerators=["H100", "T4"], log=lines.append, poll_s=1)
    text = "\n".join(lines)
    calls = (vm / "calls").read_text()

    assert rc == 0, text
    assert "H100 unavailable" in text and "got T4" in text            # fell back
    assert "platform : local" in text                                   # worker output streamed via polling
    assert "hf_secretvalue" not in text                                 # secret redacted / never echoed
    assert calls.count("exec") >= 2                                      # launch + at least one poll
    assert calls.strip().splitlines()[-1].startswith("stop -s gswarm-")  # always stopped at the end
