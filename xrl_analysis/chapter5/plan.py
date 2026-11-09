"""Validate and freeze inputs before scheduling any model forward or update."""
from __future__ import annotations

import math
from pathlib import Path

from xrl_analysis.chapter5.artifacts import fingerprint, identifier, read_json, seal
from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.output_dynamics import _read_jsonl
from xrl_analysis.sae.data import ActivationCache, load_bank, write_json


def _keys(value, allowed, required=()):
    if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
        raise ValueError(f"invalid config keys; allowed={sorted(allowed)}, required={sorted(required)}")


def _path(value, base):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("input paths must be nonempty local paths")
    return str((base / Path(value).expanduser()).resolve())


def _number(value, name, *, low=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < low:
        raise ValueError(f"invalid {name}")
    return value


def build_plan(config, base, output):
    from xrl_analysis.mechanisms.rollout import SamplingSpec, audit_evaluation_prompts, validate_prompts
    from xrl_analysis.sae.dictionary import load_dictionary
    from xrl_analysis.sae.model_io import model_fingerprint

    base, root = Path(base).resolve(), Path(output).resolve()
    allowed = {"schema_version", "name", "bank", "dictionary", "tokenizer", "mechanism_config", "split", "device",
               "max_length", "feature_sets", "feature_sets_file", "scales", "checkpoints", "contrasts", "restorations",
               "generation", "training", "target", "reference", "noop_tolerance", "statistics", "selection_note"}
    _keys(config, allowed, {"schema_version", "name", "bank", "dictionary", "split", "scales", "checkpoints",
                           "contrasts", "noop_tolerance", "selection_note"})
    if config["schema_version"] != 1 or config["split"] not in ("validation", "confirmation"):
        raise ValueError("chapter5 requires schema_version=1 and a held-out validation/confirmation split")
    identifier(config["name"])
    if not isinstance(config["selection_note"], str) or not config["selection_note"].strip():
        raise ValueError("record discovery feature-selection rationale before freezing")
    shared = {k: _path(config[k], base) for k in ("bank", "dictionary", "tokenizer", "mechanism_config", "target", "reference") if config.get(k)}
    shared.update(device=config.get("device", "cpu"), max_length=config.get("max_length", 8192))
    if type(shared["max_length"]) is not int or shared["max_length"] < 2 or not isinstance(shared["device"], str):
        raise ValueError("invalid device or max_length")
    rows, bank_manifest = load_bank(shared["bank"])
    selected = [r for r in rows if r["split"] == config["split"]]
    if not selected or any(len(r["input_ids"]) > shared["max_length"] for r in selected):
        raise ValueError("held-out bank empty or longer than max_length; no silent truncation")
    dictionary = load_dictionary(shared["dictionary"])
    if dictionary.metadata["bank_id"] != bank_manifest["bank_id"]:
        raise ValueError("dictionary and bank differ")
    inputs = set(shared[k] for k in shared if k not in ("device", "max_length"))
    if bool(config.get("feature_sets")) == bool(config.get("feature_sets_file")):
        raise ValueError("supply exactly one of feature_sets or feature_sets_file")
    feature_sets = config.get("feature_sets")
    if config.get("feature_sets_file"):
        path = _path(config["feature_sets_file"], base)
        controls = read_json(path)
        if controls.get("dictionary_id") != dictionary.metadata["dictionary_id"] or controls.get("split") not in ("validation", "discovery"):
            raise ValueError("control matching artifact has wrong dictionary or selection split")
        feature_sets = controls["feature_sets"]
        inputs.add(path)
    seen, feature_ids = set(), set()
    for feature_set in feature_sets:
        _keys(feature_set, {"id", "role", "features"}, {"id", "role", "features"})
        name = identifier(feature_set["id"])
        ids = feature_set["features"]
        if name in seen or feature_set["role"] not in ("target", "control") or not ids:
            raise ValueError("feature sets need unique IDs, a role and nonempty features")
        if len(ids) != len(set(ids)) or any(type(i) is not int or not 0 <= i < dictionary.W_dec.shape[0] for i in ids):
            raise ValueError("invalid or duplicate feature IDs")
        if feature_ids.intersection(ids):
            raise ValueError("target and control sets must be disjoint")
        seen.add(name)
        feature_ids.update(ids)
    if {f["role"] for f in feature_sets} != {"target", "control"}:
        raise ValueError("include both prespecified target and control features")
    target_sizes = {len(f["features"]) for f in feature_sets if f["role"] == "target"}
    control_sizes = {len(f["features"]) for f in feature_sets if f["role"] == "control"}
    if target_sizes != control_sizes:
        raise ValueError("target/control feature sets must have matched cardinalities")
    scales = config["scales"]
    if not isinstance(scales, list) or len(set(scales)) != len(scales):
        raise ValueError("scales must be unique")
    for scale in scales:
        _number(scale, "feature scale")
    if 0 not in scales or 1 not in scales or not any(0 < s < 1 for s in scales):
        raise ValueError("include ablation=0, self-patch=1, and at least one partial dose")
    noop_tolerance = _number(config["noop_tolerance"], "noop_tolerance")
    statistics = {"draws": 2000, "seed": 42, **config.get("statistics", {})}
    _keys(statistics, {"draws", "seed"}, {"draws", "seed"})
    if type(statistics["draws"]) is not int or statistics["draws"] < 100 or type(statistics["seed"]) is not int or statistics["seed"] < 0:
        raise ValueError("bootstrap needs >=100 draws and a nonnegative integer seed")

    checkpoints, jobs = [], []
    for original in config["checkpoints"]:
        _keys(original, {"id", "model", "kind", "arm", "seed", "trainer_step", "cache"},
              {"id", "model", "kind", "arm", "seed", "trainer_step"})
        checkpoint = dict(original, model=_path(original["model"], base), dependencies=[])
        checkpoint["model_fingerprint"] = model_fingerprint(checkpoint["model"])
        inputs.add(checkpoint["model"])
        if original.get("cache"):
            checkpoint["cache"] = _path(original["cache"], base)
            cache = ActivationCache(checkpoint["cache"])
            if (cache.manifest["bank_id"] != bank_manifest["bank_id"] or cache.manifest["hook"] != dictionary.metadata["hook"]
                    or cache.manifest["state"]["model_fingerprint"] != checkpoint["model_fingerprint"]):
                raise ValueError("donor cache belongs to different bank, hook or checkpoint")
            inputs.add(checkpoint["cache"])
        checkpoints.append(checkpoint)

    if config.get("training"):
        from xrl_analysis.chapter5.training import build_training_jobs
        required = {"tokenizer", "mechanism_config", "target", "reference"}
        if required - shared.keys():
            raise ValueError(f"training needs {sorted(required)}")
        training = dict(config["training"])
        for key in ("anchor", "optimizer_state", "screening_report", "calibration_groups"):
            if training.get(key):
                training[key] = _path(training[key], base)
                inputs.add(training[key])
        training["branches"] = [dict(b) for b in training["branches"]]
        for branch in training["branches"]:
            for key in ("prompts", "schedule", "task_weights"):
                if branch.get(key):
                    branch[key] = _path(branch[key], base)
                    inputs.add(branch[key])
            validate_prompts(_read_jsonl(Path(branch["prompts"])), bank=rows)
        from xrl_analysis.mechanisms.contracts import LossContract, load_groups
        from xrl_analysis.mechanisms.targets import FeatureTarget, TargetSpec
        from xrl_analysis.mechanisms.updates import OptimizerSpec
        mechanism = read_json(shared["mechanism_config"])
        _keys(mechanism, {"loss", "optimizer", "sampling", "description"})
        contract = LossContract(**mechanism.get("loss", {}))
        OptimizerSpec(**mechanism.get("optimizer", {}))
        sampling = SamplingSpec(**mechanism.get("sampling", {}))
        if sampling.max_length != shared["max_length"] or sampling.temperature != contract.temperature:
            raise ValueError("training sampling and loss/length contract differ")
        frozen_target = read_json(shared["target"])
        target = FeatureTarget(dictionary, rows, TargetSpec(**frozen_target["spec"]))
        if canonical_fingerprint(target.definition) != canonical_fingerprint(frozen_target):
            raise ValueError("training target definition changed")
        if not set(frozen_target["spec"]["features"]) <= {i for f in feature_sets if f["role"] == "target" for i in f["features"]}:
            raise ValueError("training target must be included in the intervention target features")
        groups, saved_contract, _ = load_groups(training["calibration_groups"], bank=rows)
        if contract != saved_contract:
            raise ValueError("calibration groups use a different loss contract")
        anchor_id = model_fingerprint(training["anchor"])
        reference_id = model_fingerprint(shared["reference"])
        screening = read_json(training["screening_report"])
        from dataclasses import asdict
        if (screening["actor_id"] != anchor_id or screening["reference_id"] != reference_id
                or screening["target"]["target_id"] != frozen_target["target_id"]
                or screening["loss_contract"] != asdict(contract)):
            raise ValueError("screening provenance differs from the planned calibration")
        old_seeds = {r["rollout_seed"] for r in screening["group_records"]}
        candidates = {r["sample_id"] for r in screening["group_records"]}
        for group in groups.values():
            if any(r["actor_id"] != anchor_id or r["reference_id"] != reference_id or r["phase"] != "calibration"
                   or r["rollout_seed"] in old_seeds or r["sample_id"] not in candidates for r in group):
                raise ValueError("calibration requires independent groups at the exact screened anchor/reference")
        train_jobs, train_checkpoints = build_training_jobs(training, shared, root)
        jobs.extend(train_jobs)
        checkpoints.extend(train_checkpoints)
    else:
        training = None
    by_id, checkpoint_names = {}, set()
    for checkpoint in checkpoints:
        name = identifier(checkpoint["id"])
        if name.casefold() in checkpoint_names or checkpoint["kind"] not in ("base", "rl"):
            raise ValueError("duplicate checkpoint IDs or invalid kind")
        if type(checkpoint["seed"]) is not int or checkpoint["seed"] < 0 or type(checkpoint["trainer_step"]) is not int or checkpoint["trainer_step"] < 0:
            raise ValueError("checkpoint seed/step must be nonnegative integers")
        by_id[name] = checkpoint
        checkpoint_names.add(name.casefold())
    if len(by_id) < 2:
        raise ValueError("chapter5 needs at least two prespecified checkpoints")
    contrasts = config["contrasts"]
    contrast_ids = set()
    for contrast in contrasts:
        _keys(contrast, {"id", "left", "right"}, {"id", "left", "right"})
        name = identifier(contrast["id"])
        if name in contrast_ids or contrast["left"] not in by_id or contrast["right"] not in by_id or contrast["left"] == contrast["right"]:
            raise ValueError("contrast requires a unique ID and two distinct known checkpoints")
        contrast_ids.add(name)
    if not contrasts:
        raise ValueError("freeze at least one contrast")

    def add_job(kind, checkpoint, condition, feature_set="none", features=(), scale=1., donor=None, seed=None):
        description = dict(kind=kind, checkpoint=checkpoint["id"], condition=condition, feature_set=feature_set,
                           features=list(features), scale=float(scale))
        if donor is not None:
            description["donor"] = donor
        if seed is not None:
            description["seed"] = seed
        job_id = f"{kind}-{canonical_fingerprint(description)[:20]}"
        job = {**description, "job_id": job_id, "dependencies": list(checkpoint["dependencies"]),
               "output": str(root / "raw" / f"{job_id}.json")}
        jobs.append(job)
        return job

    for checkpoint in checkpoints:
        noop = add_job("fixed", checkpoint, "noop")
        for feature_set in feature_sets:
            for scale in scales:
                job = add_job("fixed", checkpoint, "scale-" + format(scale, "g").replace(".", "p"),
                              feature_set["id"], feature_set["features"], scale)
                job["dependencies"].append(noop["job_id"])
    # Every selected donor is either explicitly audited or extracted as a dependency.
    restorations = config.get("restorations", [])
    cache_jobs = {}
    for restoration in restorations:
        _keys(restoration, {"checkpoint", "donor"}, {"checkpoint", "donor"})
        if restoration["checkpoint"] not in by_id or restoration["donor"] not in by_id:
            raise ValueError("restoration references an unknown checkpoint")
        donor = by_id[restoration["donor"]]
        if not donor.get("cache") and donor["id"] not in cache_jobs:
            job_id = "cache-" + canonical_fingerprint(donor["id"])[:20]
            cache_jobs[donor["id"]] = job_id
            donor["cache"] = str(root / "raw" / job_id)
            jobs.append({"job_id": job_id, "kind": "cache", "checkpoint": donor["id"],
                         "dependencies": list(donor["dependencies"]), "output": donor["cache"]})
        for feature_set in feature_sets:
            job = add_job("fixed", by_id[restoration["checkpoint"]], "restore-" + donor["id"],
                          feature_set["id"], feature_set["features"], donor=donor["id"])
            if donor["id"] in cache_jobs:
                job["dependencies"].append(cache_jobs[donor["id"]])
            job["dependencies"].extend(donor["dependencies"])

    generation = config.get("generation")
    audit = None
    if generation:
        _keys(generation, {"prompts", "exclude_prompts", "samples_per_prompt", "seeds"},
              {"prompts", "exclude_prompts", "samples_per_prompt", "seeds"})
        if {"tokenizer", "mechanism_config"} - shared.keys():
            raise ValueError("generation requires tokenizer and mechanism_config")
        generation = dict(generation, prompts=_path(generation["prompts"], base),
                          exclude_prompts=[_path(p, base) for p in generation["exclude_prompts"]])
        if training:
            generation["exclude_prompts"] = sorted(set(generation["exclude_prompts"] + [b["prompts"] for b in training["branches"]]))
        if not generation["exclude_prompts"]:
            raise ValueError("generation requires the explicit training-prompt exclusion inventory")
        for path in [generation["prompts"], *generation["exclude_prompts"]]:
            inputs.add(path)
        prompts = _read_jsonl(Path(generation["prompts"]))
        excluded = [r for p in generation["exclude_prompts"] for r in _read_jsonl(Path(p))]
        audit = audit_evaluation_prompts(prompts, rows, config["split"], excluded)
        if audit["status"] != "complete":
            raise ValueError("generation audit incomplete")
        sampling = SamplingSpec(**read_json(shared["mechanism_config"]).get("sampling", {}))
        if sampling.max_length != shared["max_length"] or any(len(p["prompt_ids"]) + sampling.max_new_tokens > sampling.max_length for p in prompts):
            raise ValueError("generation length contract differs or would truncate")
        seeds = generation["seeds"]
        if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
            raise ValueError("generation seeds must be unique nonnegative integers")
        if type(generation["samples_per_prompt"]) is not int or generation["samples_per_prompt"] < 1:
            raise ValueError("positive samples_per_prompt required")
        for checkpoint in checkpoints:
            for seed in seeds:
                intact = add_job("generation", checkpoint, "intact", seed=seed)
                for feature_set in feature_sets:
                    for scale in scales:
                        job = add_job("generation", checkpoint, "scale-" + format(scale, "g").replace(".", "p"),
                                      feature_set["id"], feature_set["features"], scale, seed=seed)
                        job["dependencies"].append(intact["job_id"])
    # Topological order is deterministic even when a restore references a later checkpoint.
    ordered, pending, completed = [], list(jobs), set()
    if len({j["job_id"] for j in jobs}) != len(jobs):
        raise ValueError("duplicate job in experiment matrix")
    while pending:
        available = [j for j in pending if set(j["dependencies"]) <= completed]
        if not available:
            raise ValueError("cyclic or missing job dependency")
        for job in available:
            identifier(job["job_id"])
            ordered.append(job)
            completed.add(job["job_id"])
            pending.remove(job)
    for path in inputs:
        if root == Path(path) or root.is_relative_to(path) or Path(path).is_relative_to(root):
            raise ValueError("output and frozen inputs must not contain each other")
    sources = Path(__file__).resolve().parents[1]
    inputs.update(str(p) for folder in (sources / "chapter5", sources / "sae", sources / "mechanisms") for p in folder.glob("*.py"))
    return seal({"schema_version": 1, "name": config["name"], "output_root": str(root), "shared": shared,
                 "split": config["split"], "bank_id": bank_manifest["bank_id"],
                 "dictionary_id": dictionary.metadata["dictionary_id"], "hook": dictionary.metadata["hook"],
                 "feature_sets": feature_sets, "selection_note": config["selection_note"],
                 "checkpoints": checkpoints, "contrasts": contrasts, "jobs": ordered,
                 "training": training, "generation": generation, "generation_audit": audit,
                 "statistics": statistics, "noop_tolerance": noop_tolerance,
                 "inputs": {path: fingerprint(path) for path in sorted(inputs)}}, "plan_id")


def freeze(config_path, output):
    source, output = Path(config_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("choose a new experiment output directory")
    plan = build_plan(read_json(source), source.parent, output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "requested_config.json", read_json(source))
    write_json(output / "plan.json", plan)
    return plan
