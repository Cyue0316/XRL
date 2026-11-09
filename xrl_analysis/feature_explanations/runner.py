"""Immutable, resumable jobs; each model is loaded for one checkpoint at a time."""
from __future__ import annotations

import gc
import platform
from pathlib import Path

import torch

from xrl_analysis.chapter5.artifacts import identifier, read_json, seal, verify
from xrl_analysis.feature_dynamics.inventory import validate_cache
from xrl_analysis.feature_dynamics.prepare import merge_fsdp
from xrl_analysis.feature_explanations.contexts import context_cards
from xrl_analysis.feature_explanations.generation import evaluate_generation
from xrl_analysis.feature_explanations.measure import SegmentDonor, fit_lens, validate_features
from xrl_analysis.feature_explanations.plan import load_plan
from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.sae.data import ActivationCache, digest, load_bank, within, write_json
from xrl_analysis.sae.dictionary import load_dictionary
from xrl_analysis.sae.model_io import local_model, model_fingerprint


def job_directory(root, job):
    return within(root, "jobs/" + identifier(job["id"]))


def load_result(root, plan, job):
    directory = job_directory(root, job)
    result = read_json(within(directory, "result.json"))
    verify(result, "result_id")
    if result["plan_id"] != plan["plan_id"] or result["job"] != job:
        raise ValueError("explanation result belongs to another plan/job")
    files = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()} - {"result.json"}
    if files != set(result["files"]):
        raise ValueError("explanation job file inventory changed")
    for name, expected in result["files"].items():
        if digest(within(directory, name)) != expected:
            raise ValueError(f"explanation job artifact changed: {name}")
    return result


def _execute(plan, job, directory, tokenizer, rows):
    config = plan["config"]
    asset = plan["assets"][job["state_key"]]
    dictionary = load_dictionary(plan["dictionary"], device="cpu" if job["kind"] == "cards" else config["device"])
    if job["kind"] == "cards":
        cache = validate_cache(ActivationCache(asset["cache"]), rows, dictionary)
        options = {k: v for k, v in config["cards"].items() if k != "scope"}
        return context_cards(dictionary, cache, rows, plan["features"], tokenizer,
                             split="discovery", segment=plan["segment"], **options)
    model_path = asset["model"]
    if asset["model_format"] == "fsdp":
        model_path = within(directory, "model")
        merge_fsdp(asset["model"], model_path, expected_fingerprint=asset["source_fingerprint"])
    if model_fingerprint(model_path) != asset["model_fingerprint"]:
        raise ValueError("interpretation weights do not match the activation-cache model")
    model = local_model(model_path, config["device"], config["dtype"], attention="eager")
    try:
        layer = int(dictionary.metadata["hook"].rsplit(".", 1)[-1])
        if not 0 <= layer < len(model.get_submodule("model.layers")) - 1:
            raise ValueError("Jacobian lens needs a decoder layer before the final layer")
        if (model.get_input_embeddings().weight.shape[1] != dictionary.W_dec.shape[1] or
                max(tokenizer.get_vocab().values()) >= model.get_input_embeddings().weight.shape[0] or
                max(tokenizer.get_vocab().values()) >= model.get_output_embeddings().weight.shape[0]):
            raise ValueError("model/tokenizer/dictionary dimensions disagree")
        result = {"model_fingerprint": asset["model_fingerprint"], "dtype": config["dtype"],
                  "lens": fit_lens(model, tokenizer, dictionary, plan["features"], plan["fit_rows"],
                                   config["lens"], within(directory, "jacobian.npy")),
                  "validation": None, "generation": None}
        if config["validation"]["enabled"]:
            base = next(a for a in plan["assets"].values() if a["state"]["kind"] == "base")
            donor = SegmentDonor(ActivationCache(base["cache"]), plan["segment"])
            result["validation"] = validate_features(model, dictionary, plan["validation_rows"], plan["features"],
                plan["controls"], config["validation"], donor if asset["state"]["kind"] != "base" else None,
                config["device"], plan["max_length"])
        if plan["generation"]:
            result["generation"] = evaluate_generation(model, tokenizer, dictionary, plan["features"],
                plan["controls"], config["validation"]["scales"], plan["generation"])
        return result
    finally:
        del model, dictionary
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run(root, *, workers=1, worker_index=0, max_jobs=None):
    from transformers import AutoTokenizer
    from transformers import __version__ as transformers_version

    if type(workers) is not int or workers < 1 or type(worker_index) is not int or not 0 <= worker_index < workers:
        raise ValueError("invalid worker assignment")
    if max_jobs is not None and (type(max_jobs) is not int or max_jobs < 1):
        raise ValueError("max_jobs must be a positive integer")
    root = Path(root).resolve()
    plan = load_plan(root)
    tokenizer = AutoTokenizer.from_pretrained(plan["config"]["tokenizer"], local_files_only=True, trust_remote_code=False)
    if canonical_fingerprint(tokenizer.get_vocab()) != plan["config"]["tokenizer_vocabulary_hash"]:
        raise ValueError("frozen tokenizer vocabulary changed")
    if plan["generation"]:
        from xrl_analysis.mechanisms.rollout import math_verifier
        math_verifier()
        if tokenizer.eos_token_id is None:
            raise ValueError("free generation needs an EOS token")
    rows, _ = load_bank(plan["bank"])
    jobs = [job for i, job in enumerate(plan["jobs"]) if i % workers == worker_index]
    executed = verified = 0
    for job in jobs:
        directory = job_directory(root, job)
        if (directory / "result.json").is_file():
            load_result(root, plan, job)
            verified += 1
            continue
        if max_jobs is not None and executed >= max_jobs:
            continue
        lock = within(root, "locks/" + identifier(job["id"]) + ".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        # COSEC: exclusive files and contained paths prevent overwrites and concurrent writers.
        with lock.open("x", encoding="utf-8") as stream:
            stream.write(plan["plan_id"])
        try:
            directory.mkdir(parents=True, exist_ok=False)
            value = _execute(plan, job, directory, tokenizer, rows)
            result = seal({"plan_id": plan["plan_id"], "job": job, "result": value,
                "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                            "transformers": transformers_version, "device": plan["config"]["device"]},
                "files": {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob("*")) if p.is_file()}}, "result_id")
            write_json(within(directory, "result.json"), result)
            executed += 1
        finally:
            lock.unlink()
    return {"plan_id": plan["plan_id"], "assigned": len(jobs), "executed": executed, "verified": verified,
            "complete": executed + verified == len(jobs), "scope": "assigned worker jobs"}


def status(root):
    plan = load_plan(root)
    jobs = []
    for job in plan["jobs"]:
        directory = job_directory(root, job)
        state = "pending"
        if (directory / "result.json").is_file():
            load_result(root, plan, job)
            state = "complete_verified"
        elif directory.exists():
            state = "partial_or_running"
        jobs.append({**job, "status": state})
    return {"plan_id": plan["plan_id"], "jobs": jobs, "missing_anchors": plan["missing_anchors"],
            "complete": all(j["status"] == "complete_verified" for j in jobs)}
