"""Real subprocess smoke test, with a fixed CPU-only model inside test workers."""
import json
import subprocess

import torch

from scripts import chapter3_transfer_example as chapter
from tests.analysis.test_chapter3_transfer_example import cases, prepared
from xrl_analysis import transfer_shards as shards
from xrl_analysis.sae import model_io


# This constant is only a test entry point. Production has no arbitrary worker
# module/import/code flag, and uses the fixed chapter3 script with shell=False.
CPU_WORKER = """
from tests.analysis.test_minimal_transfer import TinyCausalModel
from xrl_analysis.sae import model_io
from scripts.chapter3_transfer_example import main
model_io.local_model = lambda *args, **kwargs: TinyCausalModel()
raise SystemExit(main())
"""


def test_real_subprocess_pool_cpu_smoke(prepared, tmp_path, monkeypatch):
    model, selection, selection_path, _ = prepared
    anchor = tmp_path / "test-anchor"
    anchor.mkdir()
    (anchor / "model.safetensors").write_bytes(b"test-only-not-loaded")
    monkeypatch.setattr(model_io, "model_fingerprint", lambda _: selection["actor_id"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test-a,GPU-test-b")
    real_popen = subprocess.Popen
    launched = []

    def cpu_popen(command, **kwargs):
        assert command[1] == str(shards.SCRIPT)
        assert kwargs["shell"] is False
        launched.append((command, kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
        # Fixed code, not interpolated input: normal CLI args remain argv items.
        return real_popen([command[0], "-c", CPU_WORKER, *command[2:]], cwd=shards.ROOT, **kwargs)

    monkeypatch.setattr(shards.subprocess, "Popen", cpu_popen)
    output = tmp_path / "real-child-process-run"
    assert chapter.main([
        "run", "--selection", str(selection_path), "--model", str(anchor),
        "--gpus", "0,1", "--no-plot", "--learning-rate", "0.01",
        "--worker-timeout", "60", "--output", str(output),
    ]) == 0
    actual = json.loads((output / "report.json").read_text())
    expected = chapter.experiment(model, selection, learning_rate=.01, log=lambda _: None)
    for key, value in expected.items():
        assert actual[key] == value, key
    assert len(launched) == 15
    assert {gpu for _, gpu in launched} == {"GPU-test-a", "GPU-test-b"}
    assert len(list((output / "logs").glob("*.log"))) == 15
    assert "finished result-4" in (output / "logs/result-4.log").read_text()
