"""Synthetic CPU checks for GPU sharding; these are not experiment results."""
from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch

from scripts import chapter3_transfer_example as chapter
from tests.analysis.test_chapter3_transfer_example import cases, prepared, prepared_four
from tests.analysis.test_minimal_transfer import TinyCausalModel
from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis import transfer_shards as shards
from xrl_analysis.sae import model_io


def rehash_record(path, mutate):
    """Intentionally replace a test artifact to exercise semantic validation."""
    record = json.loads(path.read_text())
    mutate(record)
    record["artifact_id"] = canonical_fingerprint({k: v for k, v in record.items() if k != "artifact_id"})
    path.write_text(json.dumps(record))


def synthetic_controller(prepared, tmp_path, monkeypatch, *, calibration=2):
    model, selection, selection_path, _ = prepared
    model_path = tmp_path / "synthetic-model"
    model_path.mkdir()
    # No model deserialization occurs: local_model is replaced by a fixed tiny
    # model, while real inventory/change checks still run against this file.
    (model_path / "model.safetensors").write_bytes(b"synthetic-test-only")
    monkeypatch.setattr(model_io, "model_fingerprint", lambda _: selection["actor_id"])
    loaded = []

    def tiny_model(path, device, dtype, **kwargs):
        assert path == str(model_path)
        assert device == "cpu" and dtype == "float32" and kwargs == {"attention": "sdpa"}
        loaded.append(device)
        return TinyCausalModel()

    monkeypatch.setattr(model_io, "local_model", tiny_model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(shards, "code_inventory", lambda: {"synthetic": "fixed-test-code"})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b,GPU-c,GPU-d,GPU-e,GPU-f,GPU-g,GPU-h")
    phases = []

    def cpu_jobs(output, jobs, devices, **kwargs):
        assert devices == [f"GPU-{letter}" for letter in "abcdefgh"]
        phases.append(list(reversed(jobs)))
        # Deliberately opposite completion order; selection must not depend on
        # which worker completes first. Workers still use real checked_context.
        for kind, index in reversed(jobs):
            shards.worker(output, kind, index, device="cpu", threads=kwargs["threads"])

    monkeypatch.setattr(shards, "run_jobs", cpu_jobs)
    output = tmp_path / "synthetic-sharded-run"
    args = SimpleNamespace(selection=str(selection_path), model=str(model_path), output=str(output),
                           learning_rate=0.01, calibration_sources=calibration, noise_floor=1e-7,
                           no_plot=True, gpus="0,1,2,3,4,5,6,7", worker_threads=1, worker_timeout=30.)
    expected = chapter.experiment(model, selection, learning_rate=args.learning_rate,
                                  max_calibration=calibration, noise_floor=args.noise_floor, log=lambda _: None)
    previous_threads = torch.get_num_threads()
    try:
        shards.run_sharded(args)
    finally:
        torch.set_num_threads(previous_threads)
    report = json.loads((output / "report.json").read_text())
    context, loaded_selection = shards.checked_context(output)
    assert loaded_selection == selection
    return output, context, selection, report, expected, phases, loaded, args


@pytest.mark.parametrize("calibration", [0, 2])
def test_cpu_shards_equal_serial_with_reverse_completion(prepared, tmp_path, monkeypatch, calibration):
    output, context, selection, report, expected, phases, loaded, args = synthetic_controller(
        prepared, tmp_path, monkeypatch, calibration=calibration)
    for key, value in expected.items():
        assert report[key] == value, key
    assert len(report["pairs"]) == 25
    assert len(report["calibration"]) == 10 * calibration
    assert report["calibrated_source_indices"] == ([1, 2] if calibration else [])
    assert report["cuda_visible_devices"] == [f"GPU-{letter}" for letter in "abcdefgh"]
    assert len(loaded) == 10 + calibration
    assert phases[0][0] == ("probe", 4) and phases[1][0] == ("result", 4)
    assert all(a["calibration_baseline_drift"] == [0.] * 5 for a in report["calibration_anchors"])
    assert not shards.shard_path(output, "source", 0, "pt").exists()
    zero = shards.read_shard(output, context, "source", 0)
    assert zero["gradient"] is None and zero["data"]["gradient_norm"] == 0
    assert all(p["kappa"] is None and p["actual_delta"] is None for p in report["pairs"][:5])
    original = (output / "report.json").read_bytes()
    with pytest.raises(FileExistsError):
        shards.run_sharded(args)
    assert (output / "report.json").read_bytes() == original


def test_merge_rejects_duplicate_pairs_and_missing_result(prepared, tmp_path, monkeypatch):
    output, context, selection, *_ = synthetic_controller(prepared, tmp_path, monkeypatch)
    path = shards.shard_path(output, "result", 4)
    original = path.read_bytes()
    rehash_record(path, lambda r: r["data"]["pairs"].__setitem__(1, deepcopy(r["data"]["pairs"][0])))
    with pytest.raises(ValueError, match="incomplete, duplicate or reordered"):
        shards.merge_shards(output, context, selection)
    path.write_bytes(original)
    path.rename(path.with_suffix(".held"))
    with pytest.raises(FileNotFoundError):
        shards.merge_shards(output, context, selection)


def test_changed_model_inventory_stops_workers(prepared, tmp_path, monkeypatch):
    output, context, *_ = synthetic_controller(prepared, tmp_path, monkeypatch, calibration=0)
    from pathlib import Path
    model_file = Path(context["model_path"]) / "model.safetensors"
    model_file.write_bytes(b"changed-synthetic-test-only")
    with pytest.raises(ValueError, match="model files changed"):
        shards.checked_context(output)


def test_calibration_uses_worker_local_baseline_not_other_gpu_baseline(prepared, tmp_path, monkeypatch):
    output, context, selection, report, *_ = synthetic_controller(prepared, tmp_path, monkeypatch)
    records = [shards.read_shard(output, context, "probe", i) for i in range(5)]
    gradients = [shards.load_shard_gradient(output, r) for r in records]
    for record in records:
        record["data"]["baseline"] += .25
        record["data"]["no_update"] = .125
    source_record = shards.read_shard(output, context, "source", 1)
    source_gradient = shards.load_shard_gradient(output, source_record)
    result = shards.finish_source(TinyCausalModel(), selection, 1, source_record["data"], source_gradient,
                                  records, gradients, calibrate=True, learning_rate=.01, noise_floor=1e-7)
    assert result["pairs"] == report["pairs"][5:10]
    assert result["calibration"] == report["calibration"][:10]
    assert result["calibration_baseline_drift"] == [-.25] * 5
    assert result["calibration_no_update_absolute_deltas"] == [0.] * 5


@pytest.fixture
def cache_root(tmp_path):
    (tmp_path / "shards").mkdir()
    return tmp_path, {"run_id": "test-run", "selection_id": "test-selection", "model_fingerprint": "test-anchor"}


def test_gradient_cache_is_restricted_mmap_and_refuses_overwrite(cache_root, monkeypatch):
    output, context = cache_root
    gradient = {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    record = shards.write_shard(output, context, "probe", 0, {"baseline": -2.}, gradient)
    actual_load = torch.load
    calls = []

    def checked_load(path, **kwargs):
        calls.append(kwargs)
        return actual_load(path, **kwargs)

    monkeypatch.setattr(torch, "load", checked_load)
    restored = shards.load_shard_gradient(output, shards.read_shard(output, context, "probe", 0))
    assert torch.equal(restored["weight"], gradient["weight"])
    assert calls == [{"map_location": "cpu", "weights_only": True, "mmap": True}]
    with pytest.raises(FileExistsError):
        shards.write_shard(output, context, "probe", 0, {}, gradient)
    assert shards.read_shard(output, context, "probe", 0) == record
    with shards.shard_path(output, "probe", 0, "pt").open("ab") as stream:
        stream.write(b"corrupted")
    with pytest.raises(ValueError, match="digest"):
        shards.load_shard_gradient(output, record)


@pytest.mark.parametrize("field", ["run_id", "selection_id", "model_fingerprint", "kind", "index"])
def test_shard_identity_mismatch_rejected_even_with_valid_digest(cache_root, field):
    output, context = cache_root
    shards.write_shard(output, context, "source", 0, {"gradient_norm": 0.})
    path = shards.shard_path(output, "source", 0)
    rehash_record(path, lambda r: r.__setitem__(field, 4 if field == "index" else "foreign"))
    with pytest.raises(ValueError, match="identity mismatch"):
        shards.read_shard(output, context, "source", 0)


def test_tampered_manifest_zero_cache_and_invalid_gradient_rejected(cache_root):
    output, context = cache_root
    record = shards.write_shard(output, context, "source", 0, {"gradient_norm": 0.})
    with pytest.raises(ValueError, match="missing"):
        shards.load_shard_gradient(output, record)
    path = shards.shard_path(output, "source", 0)
    bad = deepcopy(record)
    bad["data"]["gradient_norm"] = 1.
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="fingerprint"):
        shards.read_shard(output, context, "source", 0)
    for index, gradient in enumerate(({"weight": torch.ones(2, dtype=torch.float64)},
                                      {"weight": torch.tensor([float("nan")])}), start=1):
        with pytest.raises(ValueError, match="finite CPU FP32"):
            shards.write_shard(output, context, "source", index, {}, gradient)
        assert not shards.shard_path(output, "source", index).exists()


def test_positive_signal_but_cancelled_parameter_gradient_has_zero_kappa(cases):
    _, groups, probes = cases
    selection = chapter.select_cases(groups, probes, max_length=32)
    source = {"group_id": selection["groups"][1]["group_id"], "difficulty": "hard", "S": 2., "gradient_norm": 0.}
    records = [{"data": {"baseline": -1., "no_update": 0.}} for _ in probes]
    result = shards.finish_source(None, selection, 1, source, None, records, [], calibrate=False,
                                  learning_rate=.01, noise_floor=1e-7)
    assert len(result["pairs"]) == 5 and result["calibration"] == []
    assert all(p["kappa"] == 0. and p["predicted_delta"] == 0. and p["actual_delta"] is None
               for p in result["pairs"])


@pytest.mark.parametrize("spec,mask,expected", [("0,2", None, ["0", "2"]),
                                                ("1,0", "3,5", ["5", "3"]),
                                                ("0", "GPU-abc,GPU-def", ["GPU-abc"])])
def test_gpu_resolution_respects_inherited_visibility(spec, mask, expected):
    assert shards.resolve_gpus(spec, mask) == expected


@pytest.mark.parametrize("spec,mask", [("0,0", None), ("-1", None), ("0;echo x", None),
                                      ("2", "3,5"), ("0", "-1"), ("0", ""), ("", None)])
def test_gpu_resolution_rejects_duplicates_invalid_ordinals_and_masks(spec, mask):
    with pytest.raises(ValueError):
        shards.resolve_gpus(spec, mask)


def test_cli_rejects_device_and_gpu_flags_together_before_any_work(tmp_path):
    output = tmp_path / "must-not-exist"
    with pytest.raises(SystemExit) as error:
        chapter.main(["run", "--selection", "not-read.json", "--model", "not-read-model",
                      "--output", str(output), "--device", "cpu", "--gpus", "0,1"])
    assert error.value.code == 2 and not output.exists()
    args = chapter.parser().parse_args(["run", "--selection", "selection.json", "--model", "model",
                                       "--output", str(output), "--gpus", "0,1", "--worker-threads", "2"])
    assert args.gpus == "0,1" and args.worker_threads == 2


def test_scheduler_uses_argument_lists_one_job_per_gpu_and_refills(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    (tmp_path / "shards").mkdir()
    active, calls, processes = {}, [], []

    class Process:
        def __init__(self, command, *, env, stdout, stderr, shell):
            assert isinstance(command, list) and shell is False
            assert command[:3] == [shards.sys.executable, str(shards.SCRIPT), "_shard-worker"]
            assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "2"
            assert stderr == shards.subprocess.STDOUT
            self.device = env["CUDA_VISIBLE_DEVICES"]
            assert self.device not in active
            self.kind = command[command.index("--kind") + 1]
            self.index = int(command[command.index("--index") + 1])
            self.remaining = 3 if self.index == 0 else 1
            self.done = False
            self.stream = stdout
            active[self.device] = self
            calls.append((self.device, self.kind, self.index))
            processes.append(self)

        def poll(self):
            if self.done:
                return 0
            self.remaining -= 1
            if self.remaining:
                return None
            self.done = True
            del active[self.device]
            shards.shard_path(tmp_path, self.kind, self.index).write_text("{}")
            return 0

    monkeypatch.setattr(shards.subprocess, "Popen", Process)
    monkeypatch.setattr(shards.time, "sleep", lambda _: None)
    shards.run_jobs(tmp_path, [("probe", i) for i in range(4)], ["GPU-a", "GPU-b"],
                    threads=2, timeout=30, log=lambda _: None)
    assert calls == [("GPU-a", "probe", 0), ("GPU-b", "probe", 1),
                     ("GPU-b", "probe", 2), ("GPU-b", "probe", 3)]
    assert not active and all(p.stream.closed for p in processes)


def test_scheduler_failure_terminates_and_reaps_other_workers(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    (tmp_path / "shards").mkdir()
    processes = []

    class Process:
        def __init__(self, command, **kwargs):
            self.index = int(command[command.index("--index") + 1])
            self.stream = kwargs["stdout"]
            self.terminated = self.waited = False
            processes.append(self)

        def poll(self):
            return 7 if self.index == 0 else (-15 if self.terminated else None)

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            self.waited = True
            return self.poll()

    monkeypatch.setattr(shards.subprocess, "Popen", Process)
    with pytest.raises(RuntimeError, match="failed .*exit 7"):
        shards.run_jobs(tmp_path, [("probe", i) for i in range(3)], ["GPU-a", "GPU-b"], log=lambda _: None)
    assert len(processes) == 2
    assert processes[1].terminated
    assert all(p.waited and p.stream.closed for p in processes)
    assert not (tmp_path / "report.json").exists()


def test_cpu_four_class_shards_equal_serial(prepared_four, tmp_path, monkeypatch):
    output, context, selection, report, expected, phases, loaded, args = synthetic_controller(prepared_four, tmp_path, monkeypatch)
    for key, value in expected.items():
        assert report[key] == value, key
    assert len(report["pairs"]) == 16
    assert len(report["calibration"]) == 16
    assert report["calibrated_source_indices"] == [0, 1]
    assert phases[0][0] == ("probe", 3) and phases[1][0] == ("result", 3)
    assert phases[0] == [("probe", 3), ("probe", 2), ("probe", 1), ("probe", 0), ("source", 3),
                         ("source", 2), ("source", 1), ("source", 0)]
    assert all(a["calibration_baseline_drift"] == [0.] * 4 for a in report["calibration_anchors"])
    assert len(loaded) == 8 + 2  # four probe + four source workers, both calibrations reload the model


def test_worker_rejects_shard_index_outside_frozen_class_count(prepared_four, tmp_path, monkeypatch):
    output, *_ = synthetic_controller(prepared_four, tmp_path, monkeypatch, calibration=0)
    with pytest.raises(ValueError, match="outside the frozen 4-class selection"):
        shards.worker(output, "result", 4, device="cpu", threads=1)
    assert not shards.shard_path(output, "result", 4).exists()
