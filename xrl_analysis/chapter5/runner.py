"""Execute only frozen built-in jobs; resume by verified artifacts, not existence."""
from __future__ import annotations

import csv
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from xrl_analysis.chapter5.artifacts import fingerprint, load_plan, load_result, read_json, save_result
from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.output_dynamics import _read_jsonl
from xrl_analysis.sae.data import within, write_json
from xrl_analysis.third_party import REPO_ROOT


def job_command(plan, job):
    """An argv list, never a shell command or arbitrary import from a manifest."""
    shared = plan["shared"]
    if job["kind"] in ("calibration", "train"):
        if job["module"] != "xrl_analysis.mechanisms" or job["argv"][0] not in ("calibrate", "run"):
            raise ValueError("unsupported training command")
        return [sys.executable, "-m", "xrl_analysis.mechanisms", *job["argv"]]
    checkpoint = next(c for c in plan["checkpoints"] if c["id"] == job["checkpoint"])
    common = ["--model", checkpoint["model"], "--device", shared["device"],
              "--max-length", str(shared["max_length"]), "--output", job["output"]]
    if job["kind"] == "cache":
        from xrl_analysis.sae.model_io import model_fingerprint
        state = {"state_id": checkpoint["id"], **{k: checkpoint[k] for k in ("kind", "arm", "seed", "trainer_step")},
                 "model_fingerprint": model_fingerprint(checkpoint["model"])}
        path = within(plan["output_root"], f"states/{checkpoint['id']}.json")
        if path.exists():
            if read_json(path) != state:
                raise ValueError("checkpoint changed before donor extraction")
        else:
            write_json(path, state)
        return [sys.executable, "-m", "xrl_analysis.sae", "extract", *common, "--bank", shared["bank"],
                "--state", str(path), "--layer", plan["hook"].rsplit(".", 1)[-1], "--dtype", "float32"]
    if job["kind"] == "fixed":
        mode = "restore" if job.get("donor") else "noop" if job["condition"] == "noop" else "feature-scale"
        argv = [sys.executable, "-m", "xrl_analysis.sae", "intervene", *common, "--bank", shared["bank"],
                "--dictionary", shared["dictionary"], "--split", plan["split"], "--dtype", "float32", "--mode", mode,
                "--scale", str(job["scale"])]
        if job["features"]:
            argv += ["--features", *map(str, job["features"])]
        if job.get("donor"):
            donor = next(c for c in plan["checkpoints"] if c["id"] == job["donor"])
            argv += ["--donor", donor["cache"]]
        return argv
    if job["kind"] == "generation":
        generation = plan["generation"]
        argv = [sys.executable, "-m", "xrl_analysis.mechanisms", "generate-eval", *common,
                "--bank", shared["bank"], "--split", plan["split"], "--tokenizer", shared["tokenizer"],
                "--config", shared["mechanism_config"], "--prompts", generation["prompts"],
                "--seed", str(job["seed"]), "--samples-per-prompt", str(generation["samples_per_prompt"]),
                "--feature-scale", str(job["scale"])]
        for path in generation["exclude_prompts"]:
            argv += ["--exclude-prompts", path]
        if job["condition"] != "intact":
            argv += ["--dictionary", shared["dictionary"], "--features", *map(str, job["features"])]
        return argv
    raise ValueError(f"unsupported job kind: {job['kind']}")


def _validate_output(plan, job, result, completed, expected_models=None):
    if job["kind"] in ("fixed", "generation"):
        from xrl_analysis.sae.model_io import model_fingerprint
        checkpoint = next(c for c in plan["checkpoints"] if c["id"] == job["checkpoint"])
        expected_models = expected_models if expected_models is not None else {}
        if checkpoint["id"] not in expected_models:
            expected_models[checkpoint["id"]] = checkpoint.get("model_fingerprint") or model_fingerprint(checkpoint["model"])
        if result.get("model_fingerprint") != expected_models[checkpoint["id"]]:
            raise ValueError("readout model fingerprint differs from the planned checkpoint")
        if result.get("features") != job["features"] or result.get("feature_scale") != job["scale"]:
            raise ValueError("readout feature set or dose differs from plan")
    if job["kind"] == "calibration":
        from xrl_analysis.chapter5.training import calibration_gate
        gate = calibration_gate(result, plan["training"]["calibration_criteria"])
        if not gate["passed"]:
            raise ValueError(f"calibration criteria failed: {gate}")
        result["chapter5_calibration_gate"] = gate
    if job["kind"] == "train" and not result.get("complete"):
        raise ValueError("training artifact is not complete")
    if job["kind"] == "fixed":
        from xrl_analysis.sae.data import load_bank
        rows, _ = load_bank(plan["shared"]["bank"])
        expected = {r["response_id"]: r for r in rows if r["split"] == plan["split"]}
        if (result.get("bank_id") != plan["bank_id"] or result.get("dictionary_id") != plan["dictionary_id"]
                or result.get("split") != plan["split"]):
            raise ValueError("fixed readout identity differs from plan")
        actual = result.get("records", [])
        if len(actual) != len(expected) or {r["response_id"] for r in actual} != expected.keys():
            raise ValueError("incomplete fixed-text readouts")
        mode = "restore" if job.get("donor") else "noop" if job["condition"] == "noop" else "feature-scale"
        if result.get("mode") != mode or any(r[k] != expected[r["response_id"]][k] for r in actual for k in ("sample_id", "difficulty_initial")):
            raise ValueError("fixed-text condition or record identity changed")
        if any(not math.isfinite(r[k]) for r in actual for k in ("baseline_mean_logp", "changed_mean_logp", "delta_ce")):
            raise ValueError("non-finite fixed-text readout")
        if (job["condition"] == "noop" or (not job.get("donor") and job["scale"] == 1)
                or job.get("donor") == job["checkpoint"]):
            if max(abs(r["delta_ce"]) for r in actual) > plan["noop_tolerance"]:
                raise ValueError("no-op/self-patch exceeds the frozen numerical tolerance")
    if job["kind"] == "generation":
        audit = result.get("evaluation_audit", result.get("leakage_audit", {}))
        if audit.get("status") != "complete":
            raise ValueError("generation held-out audit is incomplete")
        if audit != plan["generation_audit"]:
            raise ValueError("generation held-out audit differs from the frozen plan")
        prompts = {r["sample_id"]: r for r in _read_jsonl(Path(plan["generation"]["prompts"]))}
        count = plan["generation"]["samples_per_prompt"]
        expected = {(sample, index) for sample in prompts for index in range(count)}
        actual = result.get("records", [])
        if (result.get("seed") != job["seed"] or result.get("samples_per_prompt") != count
                or result.get("questions") != len(prompts) or len(actual) != len(expected)
                or {(r["sample_id"], r["sample_index"]) for r in actual} != expected):
            raise ValueError("incomplete generation question/sample matrix")
        for row in actual:
            prompt = prompts[row["sample_id"]]
            if (any(row[k] != prompt[k] for k in ("family_id", "difficulty_initial"))
                    or not math.isfinite(row["reward"])
                    or row["seed"] != int(canonical_fingerprint([job["seed"], row["sample_id"], row["sample_index"]])[:15], 16)):
                raise ValueError("generation identity, paired RNG seed or reward invalid")
        if job["condition"] != "intact" and result.get("dictionary_id") != plan["dictionary_id"]:
            raise ValueError("generation dictionary differs from plan")
        if job["condition"] != "intact" and job["scale"] == 1:
            baseline = next(c["result"] for c in completed.values() if c["job"]["kind"] == "generation"
                            and c["job"]["checkpoint"] == job["checkpoint"] and c["job"].get("seed") == job["seed"]
                            and c["job"]["condition"] == "intact")
            key = lambda r: (r["sample_id"], r["sample_index"], r["seed"])
            a, b = ({key(r): (r["response_ids"], r["reward"]) for r in report["records"]} for report in (baseline, result))
            if a != b:
                raise ValueError("self-patch generation differs from paired intact sampling")


def run(root, *, kinds=None, max_jobs=None, retry_failed=False):
    root = Path(root).resolve()
    plan = load_plan(root)
    if max_jobs is not None and (type(max_jobs) is not int or max_jobs < 1):
        raise ValueError("max_jobs must be positive")
    supported = {"calibration", "train", "cache", "fixed", "generation"}
    kinds = set(kinds) if kinds is not None else supported
    if not kinds or kinds - supported:
        raise ValueError("kinds must contain supported job kinds")
    by_id = {j["job_id"]: j for j in plan["jobs"]}
    desired = {j["job_id"] for j in plan["jobs"] if j["kind"] in kinds}
    pending = list(desired)
    while pending:
        for dependency in by_id[pending.pop()]["dependencies"]:
            if dependency not in desired:
                desired.add(dependency)
                pending.append(dependency)
    # COSEC: an exclusive lock prevents simultaneous workers from overwriting a job.
    lock = root / ".run.lock"
    with lock.open("x") as handle:
        handle.write(f"pid={os.getpid()}\n")
    completed, executed, expected_models = {}, 0, {}
    try:
        for job in plan["jobs"]:
            if job["job_id"] not in desired:
                continue
            output = Path(job["output"])
            # COSEC: both frozen job outputs and later rename destinations stay within this run.
            within(root, str(output.relative_to(root)))
            destination = within(root, f"results/{job['job_id']}.json")
            if destination.exists():
                envelope = load_result(root, plan, job)
                if fingerprint(output) != envelope["result"]["chapter5_artifact_sha256"]:
                    raise ValueError("completed raw artifact changed")
                completed[job["job_id"]] = envelope
                continue
            if max_jobs is not None and executed >= max_jobs:
                break
            if set(job["dependencies"]) - completed.keys():
                raise ValueError("dependency not completed")
            if output.exists():
                if not retry_failed:
                    raise FileExistsError(f"partial/unaccepted output {output}; inspect logs and use --retry-failed to archive and rerun")
                archived = within(root, f"failed/{job['job_id']}-{time.time_ns()}")
                archived.parent.mkdir(parents=True, exist_ok=True)
                output.rename(archived)
            output.parent.mkdir(parents=True, exist_ok=True)
            argv = job_command(plan, job)
            log = within(root, f"logs/{job['job_id']}-{time.time_ns()}.log")
            log.parent.mkdir(parents=True, exist_ok=True)
            print(f"Starting {job['job_id']} ({job['kind']}); log={log}", flush=True)
            with log.open("x") as stream:
                # COSEC: fixed module allowlist and argument arrays; no shell expansion.
                process = subprocess.run(argv, shell=False, cwd=REPO_ROOT, stdout=stream, stderr=subprocess.STDOUT)
            if process.returncode:
                raise RuntimeError(f"job {job['job_id']} failed with exit {process.returncode}; see {log}")
            if job["kind"] == "cache":
                result = read_json(output / "manifest.json")
            elif job["kind"] == "train":
                result = read_json(output / "run.json")
            else:
                result = read_json(output)
            _validate_output(plan, job, result, completed, expected_models)
            result["chapter5_artifact_sha256"] = fingerprint(output)
            envelope = save_result(root, plan, job, result)
            completed[job["job_id"]] = envelope
            executed += 1
        return {"plan_id": plan["plan_id"], "executed": executed, "verified_completed": len(completed),
                "requested_jobs": len(desired), "complete": len(completed) == len(desired)}
    finally:
        lock.unlink()


def summarize_run(root, output):
    from xrl_analysis.chapter5.statistics import summarize
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("summary output exists; choose a new path")
    plan = load_plan(root)
    reports = []
    for job in plan["jobs"]:
        report = load_result(root, plan, job)
        if fingerprint(job["output"]) != report["result"]["chapter5_artifact_sha256"]:
            raise ValueError("raw result or upstream training/calibration/cache changed before statistics")
        if job["kind"] in ("fixed", "generation"):
            reports.append(report)
    summary = summarize(plan, reports, **plan["statistics"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", summary)
    with (output / "question_effects.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["job_id", "kind", "checkpoint", "condition", "feature_set",
                                                   "sample_id", "difficulty_initial", "effect", "baseline", "changed"])
        writer.writeheader()
        for job in summary["job_effects"]:
            for question in job["question_records"]:
                writer.writerow({**{k: job[k] for k in ("job_id", "kind", "checkpoint", "condition", "feature_set")},
                                 **{k: question.get(k) for k in ("sample_id", "difficulty_initial", "effect", "baseline", "changed")}})
    return summary
