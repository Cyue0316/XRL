"""Independent GPU jobs for the frozen Chapter 3 example (not DDP training).

Gradients are computed once, written to immutable CPU caches, then memory-mapped
by source workers. All G8 responses stay together. Only complete, identity-checked
shards are merged, always in the frozen selected-class order (at most five).
"""
from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.sae.data import digest, within, write_json

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/chapter3_transfer_example.py"


def resolve_gpus(spec, visible_devices=None):
    """CLI ordinals index the caller's visible devices, never bypass its mask."""
    values = spec.split(",")
    if not values or any(not re.fullmatch(r"[0-9]+", v.strip()) for v in values):
        raise ValueError("--gpus needs comma-separated nonnegative visible GPU ordinals")
    indices = [int(v) for v in values]
    if len(set(indices)) != len(indices):
        raise ValueError("--gpus contains duplicate GPU ordinals")
    if visible_devices is None:
        return [str(i) for i in indices]
    visible = [v.strip() for v in visible_devices.split(",")]
    if (not all(visible) or "-1" in visible or len(set(visible)) != len(visible)
            or max(indices) >= len(visible)):
        raise ValueError("--gpus is outside CUDA_VISIBLE_DEVICES or the inherited mask is invalid")
    return [visible[i] for i in indices]


def model_inventory(path):
    """Cheap change guard around the parent's one full checkpoint hash."""
    root = Path(path).resolve()
    files = sorted([*root.glob("*.safetensors"), *root.glob("*.json")])
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("no local safetensors weights; merge/export checkpoint first")
    result = {}
    for path in files:
        stat = path.stat()
        result[path.name] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    return result


def code_inventory():
    paths = [SCRIPT, Path(__file__), ROOT / "xrl_analysis/minimal_transfer.py",
             ROOT / "xrl_analysis/mechanisms/objective.py", ROOT / "xrl_analysis/mechanisms/contracts.py",
             ROOT / "xrl_analysis/sae/model_io.py"]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def checked_context(output):
    from scripts.chapter3_transfer_example import load_selection, validate_experiment_options

    context = json.loads((Path(output) / "shard_run.json").read_text())
    expected = canonical_fingerprint({k: v for k, v in context.items() if k != "run_id"})
    if context.get("run_id") != expected or context.get("kind") != "chapter3-sharded-run":
        raise ValueError("shard run fingerprint or kind mismatch")
    selection = load_selection(Path(output) / "selection.json")
    if selection["selection_id"] != context["selection_id"] or selection["actor_id"] != context["model_fingerprint"]:
        raise ValueError("shard selection/anchor mismatch")
    validate_experiment_options(context["learning_rate"], context["max_calibration"], context["noise_floor"])
    if context["model_inventory"] != model_inventory(context["model_path"]):
        raise ValueError("model files changed during the sharded run")
    if context["code_inventory"] != code_inventory():
        raise ValueError("analysis code changed during the sharded run")
    return context, selection


def shard_path(output, kind, index, suffix="json"):
    # 以下为安全注释COSEC：artifact names are fixed enums and indices, never input IDs or arbitrary paths.
    # Class count never exceeds five, so the structural index bound stays five.
    if kind not in ("probe", "source", "result") or type(index) is not int or not 0 <= index < 5:
        raise ValueError("invalid shard kind/index")
    if suffix not in ("json", "pt"):
        raise ValueError("invalid shard suffix")
    return within(Path(output) / "shards", f"{kind}-{index}.{suffix}")


def write_shard(output, context, kind, index, data, gradient=None):
    import torch

    target = shard_path(output, kind, index)
    if target.exists():
        raise FileExistsError(f"shard exists: {target}")
    descriptor = None
    if gradient is not None:
        if not gradient or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu"
                               or t.dtype != torch.float32 or not torch.isfinite(t).all()
                               for t in gradient.values()):
            raise ValueError("cached gradients must be nonempty finite CPU FP32 tensors")
        path = shard_path(output, kind, index, "pt")
        # Exclusive creation; the JSON completion marker is published only after
        # the full tensor file and its digest are ready. No extra full-vector clone.
        with path.open("xb") as stream:
            torch.save(gradient, stream)
        descriptor = {"file": path.name, "sha256": digest(path)}
    record = {"schema_version": 1, "run_id": context["run_id"], "kind": kind, "index": index,
              "selection_id": context["selection_id"], "model_fingerprint": context["model_fingerprint"],
              "data": data, "gradient": descriptor}
    record["artifact_id"] = canonical_fingerprint(record)
    write_json(target, record)
    return record


def read_shard(output, context, kind, index):
    path = shard_path(output, kind, index)
    record = json.loads(path.read_text())
    expected = canonical_fingerprint({k: v for k, v in record.items() if k != "artifact_id"})
    if record.get("artifact_id") != expected:
        raise ValueError(f"shard fingerprint mismatch: {path}")
    for key, value in {"schema_version": 1, "run_id": context["run_id"], "kind": kind, "index": index,
                       "selection_id": context["selection_id"], "model_fingerprint": context["model_fingerprint"]}.items():
        if record.get(key) != value:
            raise ValueError(f"shard identity mismatch ({key}): {path}")
    return record


def load_shard_gradient(output, record):
    import torch

    descriptor = record["gradient"]
    if descriptor is None:
        raise ValueError("required gradient cache is missing")
    path = shard_path(output, record["kind"], record["index"], "pt")
    if descriptor["file"] != path.name or digest(path) != descriptor["sha256"]:
        raise ValueError("gradient cache path or digest mismatch")
    # 以下为安全注释COSEC：restricted tensor-only loading; mmap shares read-only
    # cache pages across workers instead of copying five gradients per process.
    gradient = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(gradient, dict) or not gradient or any(
            not isinstance(n, str) or not isinstance(t, torch.Tensor) or t.dtype != torch.float32
            or t.device.type != "cpu" or not torch.isfinite(t).all() for n, t in gradient.items()):
        raise ValueError("invalid cached gradient tensors")
    return gradient


def compute_gradient_shard(model, selection, kind, index):
    from scripts.chapter3_transfer_example import source_record
    from xrl_analysis.minimal_transfer import group_signal_gradient, probe_value_gradient

    if kind == "probe":
        probe = selection["probes"][index]
        baseline, gradient = probe_value_gradient(model, probe, max_length=selection["max_length"])
        repeat, _ = probe_value_gradient(model, probe, max_length=selection["max_length"], gradient=False)
        return {"response_id": probe["response_id"], "baseline": baseline,
                "no_update": abs(repeat - baseline)}, gradient
    if kind == "source":
        group = selection["groups"][index]
        stats, gradient = group_signal_gradient(model, group["rows"], max_length=selection["max_length"])
        # A zero parameter gradient can coexist with S>0 through cancellation.
        return source_record(group, stats), gradient if stats["gradient_norm"] > 0 else None
    raise ValueError("gradient job must be a probe or source")


def calibration_indices(output, context):
    count = len(context["selection_classes"])
    sources = [read_shard(output, context, "source", i)["data"] for i in range(count)]
    return [i for i, source in enumerate(sources) if source["gradient_norm"] > 0][:context["max_calibration"]]


def finish_source(model, selection, index, source, gradient, probe_records, probe_gradients, *,
                  calibrate, learning_rate, noise_floor):
    from scripts.chapter3_transfer_example import source_effect_rows
    from xrl_analysis.minimal_transfer import gradient_dot, measure_sgd_step, probe_value_gradient

    probes, max_length = selection["probes"], selection["max_length"]
    baselines = [r["data"]["baseline"] for r in probe_records]
    no_update = [r["data"]["no_update"] for r in probe_records]
    inner = [gradient_dot(g, gradient) for g in probe_gradients] if gradient is not None else [0.] * len(probes)
    measurements, local_baselines, local_noise = {}, [], []
    if calibrate:
        if model is None or gradient is None:
            raise ValueError("calibration requires the anchor model and a nonzero source gradient")
        # Baselines must be recomputed on THIS GPU: cross-device numerical drift
        # must never be counted as an SGD effect. No-op noise is also local.
        for probe in probes:
            value, _ = probe_value_gradient(model, probe, max_length=max_length, gradient=False)
            repeat, _ = probe_value_gradient(model, probe, max_length=max_length, gradient=False)
            local_baselines.append(value)
            local_noise.append(abs(repeat - value))
        for factor in (1., .5):
            measurements[factor] = measure_sgd_step(model, gradient, probes, learning_rate * factor,
                                                    max_length=max_length, probe_gradients=probe_gradients)
    pairs, calibration = source_effect_rows(
        source, probes, inner, learning_rate=learning_rate, noise_floor=noise_floor,
        baselines=local_baselines if calibrate else baselines,
        no_update=local_noise if calibrate else no_update, measurements=measurements)
    return {"group_id": selection["groups"][index]["group_id"], "pairs": pairs, "calibration": calibration,
            "calibration_anchor_baselines": local_baselines, "calibration_no_update_absolute_deltas": local_noise,
            "calibration_baseline_drift": [a - b for a, b in zip(local_baselines, baselines)]}


def worker(output, kind, index, *, device="cuda:0", threads=1):
    import torch
    from xrl_analysis.sae.model_io import local_model

    if threads < 1:
        raise ValueError("worker threads must be positive")
    torch.set_num_threads(threads)
    output = Path(output).resolve()
    shard_path(output, kind, index)  # validate before using index or creating files
    context, selection = checked_context(output)
    if not 0 <= index < len(selection["groups"]):
        raise ValueError(f"shard index {index} is outside the frozen {len(selection['groups'])}-class selection")
    start = time.monotonic()
    print(f"start {kind}-{index} on {device}; CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}", flush=True)
    if kind in ("probe", "source"):
        model = local_model(context["model_path"], device, "float32", attention="sdpa")
        data, gradient = compute_gradient_shard(model, selection, kind, index)
        checked_context(output)
        write_shard(output, context, kind, index, data, gradient)
    else:
        source_record = read_shard(output, context, "source", index)
        source = source_record["data"]
        probe_records = [read_shard(output, context, "probe", i) for i in range(len(selection["probes"]))]
        nonzero = source["gradient_norm"] > 0
        gradient = load_shard_gradient(output, source_record) if nonzero else None
        probe_gradients = [load_shard_gradient(output, r) for r in probe_records] if nonzero else []
        calibrate = index in calibration_indices(output, context)
        model = local_model(context["model_path"], device, "float32", attention="sdpa") if calibrate else None
        data = finish_source(model, selection, index, source, gradient, probe_records, probe_gradients,
                             calibrate=calibrate, learning_rate=context["learning_rate"], noise_floor=context["noise_floor"])
        checked_context(output)
        write_shard(output, context, kind, index, data)
    print(f"finished {kind}-{index} in {time.monotonic() - start:.1f}s", flush=True)


def run_jobs(output, jobs, devices, *, threads=1, timeout=7200., log=print):
    """Bounded dynamic pool, one subprocess per selected GPU; fail closed."""
    if not devices or len(set(devices)) != len(devices) or threads < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("need unique GPU slots, positive worker threads and finite positive timeout")
    if len(set(jobs)) != len(jobs):
        raise ValueError("duplicate shard jobs")
    for kind, index in jobs:
        shard_path(output, kind, index)
    pending, running = deque(jobs), {}
    try:
        while pending or running:
            for device in devices:
                if not pending or device in running:
                    continue
                kind, index = pending.popleft()
                path = within(Path(output) / "logs", f"{kind}-{index}.log")
                stream = path.open("x")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
                command = [sys.executable, str(SCRIPT), "_shard-worker", "--output", str(Path(output).resolve()),
                           "--kind", kind, "--index", str(index), "--worker-threads", str(threads)]
                try:
                    # 以下为安全注释COSEC：fixed executable/entry point, argument list, no shell expansion.
                    process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT, shell=False)
                except BaseException:
                    stream.close()
                    raise
                running[device] = (process, stream, time.monotonic(), kind, index, path)
                log(f"launch {kind}-{index} on GPU {device}; log={path}")
            for device, (process, stream, start, kind, index, path) in list(running.items()):
                code = process.poll()
                if code is None:
                    if time.monotonic() - start > timeout:
                        raise RuntimeError(f"shard {kind}-{index} timed out; see {path}")
                    continue
                if code != 0:
                    raise RuntimeError(f"shard {kind}-{index} failed (exit {code}); see {path}")
                if not shard_path(output, kind, index).is_file():
                    raise RuntimeError(f"shard {kind}-{index} exited without a result; see {path}")
                stream.close()
                del running[device]
                log(f"finished {kind}-{index} on GPU {device}")
            if running:
                time.sleep(.2)
    finally:
        # Terminate all remaining direct children on failure/Ctrl-C; never leave
        # background GPU jobs running after the controller exits.
        for process, *_ in running.values():
            if process.poll() is None:
                process.terminate()
        for process, stream, *_ in running.values():
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            finally:
                stream.close()


def merge_shards(output, context, selection):
    from scripts.chapter3_transfer_example import summary_report

    count = len(selection["groups"])
    sources = [read_shard(output, context, "source", i)["data"] for i in range(count)]
    probes = [read_shard(output, context, "probe", i)["data"] for i in range(count)]
    results = [read_shard(output, context, "result", i)["data"] for i in range(count)]
    calibrated = calibration_indices(output, context)
    pairs, calibration, anchors = [], [], []
    response_ids = [r["response_id"] for r in selection["probes"]]
    if [p["response_id"] for p in probes] != response_ids:
        raise ValueError("probe shard responses differ from selection")
    for i, (source, result, group) in enumerate(zip(sources, results, selection["groups"])):
        gid = group["group_id"]
        if source["group_id"] != gid or result["group_id"] != gid:
            raise ValueError("source/result shard group differs from selection")
        expected_pairs = [(gid, rid) for rid in response_ids]
        if [(p["group_id"], p["response_id"]) for p in result["pairs"]] != expected_pairs:
            raise ValueError("incomplete, duplicate or reordered source/probe pairs")
        expected_calibration = [(gid, rid, f) for f in (1., .5) for rid in response_ids] if i in calibrated else []
        if [(r["group_id"], r["response_id"], r["step_factor"]) for r in result["calibration"]] != expected_calibration:
            raise ValueError("calibration differs from the frozen canonical source plan")
        if any((p["actual_delta"] is not None) != (i in calibrated) for p in result["pairs"]):
            raise ValueError("uncalibrated actual effects must remain null")
        pairs.extend(result["pairs"])
        calibration.extend(result["calibration"])
        if i in calibrated:
            anchors.append({"group_id": gid, **{k: result[k] for k in (
                "calibration_anchor_baselines", "calibration_no_update_absolute_deltas", "calibration_baseline_drift")}})
    report = summary_report(sources, pairs, calibration, [p["baseline"] for p in probes],
                            [p["no_update"] for p in probes], learning_rate=context["learning_rate"],
                            max_calibration=context["max_calibration"], noise_floor=context["noise_floor"])
    report.update(execution="independent-gpu-shards", shard_run_id=context["run_id"],
                  calibration_anchors=anchors, calibrated_source_indices=calibrated)
    return report


def run_sharded(args):
    import torch
    from scripts.chapter3_transfer_example import load_selection, plot_report, validate_experiment_options, write_report
    from xrl_analysis.sae.model_io import model_fingerprint

    validate_experiment_options(args.learning_rate, args.calibration_sources, args.noise_floor)
    devices = resolve_gpus(args.gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
    ordinals = [int(i) for i in args.gpus.split(",")]
    if not torch.cuda.is_available() or max(ordinals) >= torch.cuda.device_count():
        raise ValueError("requested visible GPUs are unavailable; check CUDA_VISIBLE_DEVICES and --gpus")
    if args.worker_threads < 1 or not math.isfinite(args.worker_timeout) or args.worker_timeout <= 0:
        raise ValueError("worker threads and timeout must be positive")
    selection = load_selection(args.selection)
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("output exists; choose a new run directory")
    if not args.no_plot:
        import matplotlib.pyplot  # noqa: F401 -- fail before expensive work
    start = time.monotonic()
    model_path = str(Path(args.model).expanduser().resolve())
    inventory = model_inventory(model_path)
    model_id = model_fingerprint(model_path)
    if inventory != model_inventory(model_path):
        raise ValueError("model changed while fingerprinting")
    if model_id != selection["actor_id"]:
        raise ValueError("model fingerprint differs from the source rollout actor; use the exact common anchor")
    context = {"schema_version": 1, "kind": "chapter3-sharded-run", "nonce": uuid.uuid4().hex,
               "selection_id": selection["selection_id"], "model_fingerprint": model_id, "model_path": model_path,
               "model_inventory": inventory, "code_inventory": code_inventory(), "devices": devices,
               "learning_rate": args.learning_rate, "max_calibration": args.calibration_sources,
               "noise_floor": args.noise_floor, "worker_threads": args.worker_threads,
               "selection_classes": [g["rows"][0]["difficulty_initial"] for g in selection["groups"]]}
    context["run_id"] = canonical_fingerprint(context)
    output.mkdir(parents=True, exist_ok=False)
    (output / "shards").mkdir()
    (output / "logs").mkdir()
    write_json(output / "selection.json", selection)
    write_json(output / "shard_run.json", context)
    logger = lambda message: print(message, flush=True)
    logger(f"Sharded PG-only {len(context['selection_classes'])}x{len(context['selection_classes'])} analysis: "
           f"{len(devices)} GPUs; caches/logs retained in {output}")
    kwargs = {"threads": args.worker_threads, "timeout": args.worker_timeout, "log": logger}
    jobs = [(kind, i) for kind in ("source", "probe") for i in range(len(context["selection_classes"]))]
    run_jobs(output, jobs, devices, **kwargs)
    selected = calibration_indices(output, context)
    logger(f"Gradient phase complete; calibrating canonical source indices {selected}")
    run_jobs(output, [("result", i) for i in range(len(context["selection_classes"]))], devices, **kwargs)
    checked_context(output)
    report = merge_shards(output, context, selection)
    report.update(selection_id=selection["selection_id"], model_fingerprint=model_id,
                  device="sharded-cuda", visible_gpu_ordinals=ordinals, cuda_visible_devices=devices,
                  torch_version=str(torch.__version__), script_sha256=digest(SCRIPT),
                  core_sha256=digest(ROOT / "xrl_analysis/minimal_transfer.py"), shard_sha256=digest(__file__),
                  wall_seconds=time.monotonic() - start, plot_requested=not args.no_plot)
    write_report(output, report)
    if not args.no_plot:
        plot_report(report, output)
    logger(f"Finished: {output / 'report.md'}")
