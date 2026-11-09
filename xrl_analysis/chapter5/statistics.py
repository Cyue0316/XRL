"""Question-paired endpoints for the frozen chapter-five intervention plan.

All effects use the higher-is-better endpoint (mean log probability or reward).
Responses and evaluation seeds are averaged *within* a question before any
bootstrap. These evaluation-time contrasts do not identify a unique training
mediator. This module has no model, filesystem, or GPU dependencies.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def _identifier(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _condition(job):
    return (job["condition"], job["feature_set"], tuple(job["features"]), job["scale"], job.get("donor"))


def _condition_metadata(key):
    condition, feature_set, features, scale, donor = key
    return {"condition": condition, "feature_set": feature_set, "features": list(features),
            "scale": scale, **({"donor": donor} if donor is not None else {})}


def _identity(row, *, fixed):
    sample = _identifier(row.get("sample_id"), "sample_id")
    difficulty = row.get("difficulty_initial", row.get("difficulty", "unknown"))
    _identifier(difficulty, "difficulty_initial")
    if fixed and difficulty == "unknown":
        raise ValueError("fixed records require difficulty_initial")
    family = row.get("family_id")
    if family is not None:
        _identifier(family, "family_id")
    return sample, difficulty, family


def _records(job, result):
    records = result.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"job {job['job_id']} has no records")
    fixed = job["kind"] == "fixed"
    if not fixed:
        if _integer(result.get("seed"), "generation result seed") != job["seed"]:
            raise ValueError("generation result seed differs from planned seed")
    if "features" in result and result["features"] != job["features"]:
        raise ValueError("result features differ from plan")
    if "feature_scale" in result and _number(result["feature_scale"], "feature_scale") != job["scale"]:
        raise ValueError("result scale differs from plan")
    indexed, identities = {}, {}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("records must contain objects")
        sample, difficulty, family = _identity(row, fixed=fixed)
        identity = (difficulty, family)
        if sample in identities and identities[sample] != identity:
            raise ValueError("question metadata changes within a job")
        identities[sample] = identity
        if fixed:
            key = _identifier(row.get("response_id"), "response_id")
            baseline = _number(row.get("baseline_mean_logp"), "baseline_mean_logp")
            changed = _number(row.get("changed_mean_logp"), "changed_mean_logp")
            delta_ce = _number(row.get("delta_ce"), "delta_ce")
            if not math.isclose(delta_ce, baseline - changed, rel_tol=1e-7, abs_tol=1e-8):
                raise ValueError("delta_ce disagrees with baseline minus changed logp")
            values = {"baseline": baseline, "changed": changed}
        else:
            index = _integer(row.get("sample_index"), "sample_index")
            key = (sample, index)
            values = {"changed": _number(row.get("reward"), "reward"),
                      "seed": _integer(row.get("seed"), "generation record seed")}
        if key in indexed:
            raise ValueError("duplicate response/sample identity")
        indexed[key] = {"sample_id": sample, "difficulty_initial": difficulty, "family_id": family, **values}
    if not fixed:
        for sample in identities:
            indices = sorted(index for question, index in indexed if question == sample)
            if indices != list(range(len(indices))):
                raise ValueError("generation sample indices must be complete from zero")
            if "samples_per_prompt" in result and len(indices) != result["samples_per_prompt"]:
                raise ValueError("generation record count differs from samples_per_prompt")
        if "questions" in result and len(identities) != result["questions"]:
            raise ValueError("generation question count differs from result metadata")
    return indexed


def _align(left, right, *, seeds=False):
    if left.keys() != right.keys():
        raise ValueError("incomplete paired response/sample IDs")
    for key, row in left.items():
        other = right[key]
        for name in ("sample_id", "difficulty_initial", "family_id"):
            if row[name] != other[name]:
                raise ValueError(f"paired {name} mismatch")
        if seeds and row["seed"] != other["seed"]:
            raise ValueError("paired generation record seed mismatch")


def _question_average(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample_id"]].append(row)
    averaged = []
    for sample, values in sorted(grouped.items()):
        names = set(values[0]) - {"sample_id", "difficulty_initial"}
        if any(set(row) - {"sample_id", "difficulty_initial"} != names for row in values):
            raise ValueError("inconsistent question endpoint fields")
        if len({row["difficulty_initial"] for row in values}) != 1:
            raise ValueError("question difficulty changes across records or seeds")
        averaged.append({"sample_id": sample, "difficulty_initial": values[0]["difficulty_initial"],
                         **{name: float(np.mean([row[name] for row in values])) for name in sorted(names)}})
    return averaged


def _estimate(values, draws, seed):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("nonempty finite question endpoints required")
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    # Bound temporary memory independently of bank size and bootstrap draws.
    batch_size = max(1, min(128, 1_000_000 // len(values)))
    for start in range(0, draws, batch_size):
        count = min(batch_size, draws - start)
        means[start:start + count] = values[rng.integers(len(values), size=(count, len(values)))].mean(axis=1)
    return {"questions": len(values), "mean": float(values.mean()),
            "ci95": [float(x) for x in np.quantile(means, [.025, .975])],
            "ci_degenerate_single_question": len(values) == 1}


def _effects(rows, field, draws, seed):
    by_difficulty = defaultdict(list)
    for row in rows:
        by_difficulty[row["difficulty_initial"]].append(row[field])
    return {"overall": _estimate([row[field] for row in rows], draws, seed),
            "by_difficulty": {difficulty: _estimate(values, draws, seed)
                              for difficulty, values in sorted(by_difficulty.items())}}


def _job_questions(job, indexed, intact):
    rows = []
    for key, row in indexed.items():
        baseline = row["baseline"] if job["kind"] == "fixed" else intact[key]["changed"]
        rows.append({"sample_id": row["sample_id"], "difficulty_initial": row["difficulty_initial"],
                     "baseline": baseline, "changed": row["changed"], "effect": row["changed"] - baseline})
    return _question_average(rows)


def summarize(plan: dict, reports: list[dict], *, draws=2000, seed=42) -> dict:
    """Validate all planned endpoint jobs, then summarize paired question effects.

    ``contrasts`` name checkpoint IDs in ``left`` and ``right``. The interaction
    is ``(left intact - right intact) - (left intervened - right intervened)``.
    A positive value means intervention attenuates that checkpoint advantage.
    Restorations are reported per job but not forced into symmetric contrasts.
    Generation requires a complete intact/condition matrix at every eval seed.
    Optional training/calibration jobs do not participate in these endpoints.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("bootstrap draws must be a positive integer")
    _integer(seed, "bootstrap seed")
    if not isinstance(plan, dict):
        raise ValueError("plan must be an object")
    plan_id = _identifier(plan.get("plan_id"), "plan_id")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("plan requires jobs")
    by_id = {}
    for job in jobs:
        if not isinstance(job, dict):
            raise ValueError("planned jobs must be objects")
        job_id = _identifier(job.get("job_id"), "job_id")
        if job_id in by_id:
            raise ValueError("duplicate planned job_id")
        by_id[job_id] = job
        if job.get("kind") not in ("fixed", "generation"):
            continue
        for name in ("checkpoint", "condition", "feature_set"):
            _identifier(job.get(name), name)
        features = job.get("features")
        if not isinstance(features, list) or any(type(f) is not int or f < 0 for f in features) or len(set(features)) != len(features):
            raise ValueError("planned features must be unique nonnegative integers")
        _number(job.get("scale"), "planned scale")
        if job.get("donor") is not None:
            _identifier(job["donor"], "donor")
        if job["kind"] == "generation":
            _integer(job.get("seed"), "planned generation seed")
    selected = {key: job for key, job in by_id.items() if job.get("kind") in ("fixed", "generation")}
    if not selected:
        raise ValueError("no fixed or generation endpoint jobs")
    if not isinstance(reports, list):
        raise ValueError("reports must be a list")
    results, seen = {}, set()
    for report in reports:
        if not isinstance(report, dict) or report.get("plan_id") != plan_id:
            raise ValueError("report plan_id mismatch")
        job = report.get("job", {})
        if not isinstance(job, dict):
            raise ValueError("report job must be an object")
        job_id = job.get("job_id")
        if job_id not in by_id or job != by_id[job_id]:
            raise ValueError("report job differs from frozen plan")
        if job_id in seen:
            raise ValueError("duplicate job report")
        seen.add(job_id)
        if job_id in selected:
            if not isinstance(report.get("result"), dict):
                raise ValueError("job result must be an object")
            results[job_id] = report["result"]
    if results.keys() != selected.keys():
        raise ValueError(f"missing planned endpoint jobs: {sorted(selected.keys() - results.keys())}")
    indexed = {key: _records(job, results[key]) for key, job in selected.items()}

    # Same fixed bank/dictionary/split across interventions and checkpoints.
    fixed = [key for key, job in selected.items() if job["kind"] == "fixed"]
    for key in fixed[1:]:
        _align(indexed[fixed[0]], indexed[key])
        for name in ("dictionary_id", "bank_id", "split", "scope"):
            if results[key].get(name) != results[fixed[0]].get(name):
                raise ValueError(f"fixed result {name} mismatch")
    by_checkpoint = defaultdict(list)
    for key in fixed:
        by_checkpoint[selected[key]["checkpoint"]].append(key)
    for keys in by_checkpoint.values():
        for key in keys[1:]:
            if any(not math.isclose(row["baseline"], indexed[key][identity]["baseline"], rel_tol=1e-7, abs_tol=1e-8)
                   for identity, row in indexed[keys[0]].items()):
                raise ValueError("fixed baseline changes between conditions at the same checkpoint")

    generation = [key for key, job in selected.items() if job["kind"] == "generation"]
    intact_jobs, generation_groups = {}, defaultdict(dict)
    for key in generation:
        job = selected[key]
        identity = (job["checkpoint"], job["seed"])
        if job["condition"] == "intact":
            if job["features"] or job["feature_set"] != "none" or job["scale"] != 1:
                raise ValueError("intact job must use no features and scale one")
            if identity in intact_jobs:
                raise ValueError("duplicate generation intact checkpoint/seed")
            intact_jobs[identity] = key
        group = generation_groups[(job["checkpoint"], _condition(job))]
        if job["seed"] in group:
            raise ValueError("duplicate generation condition/seed")
        group[job["seed"]] = key
    for key in generation:
        job = selected[key]
        intact = intact_jobs.get((job["checkpoint"], job["seed"]))
        if intact is None:
            raise ValueError("generation condition lacks same-checkpoint same-seed intact job")
        _align(indexed[key], indexed[intact], seeds=True)
    for (checkpoint, _condition_key), group in generation_groups.items():
        expected_seeds = {value for cp, value in intact_jobs if cp == checkpoint}
        if group.keys() != expected_seeds:
            raise ValueError("generation condition has missing evaluation seed jobs")
    # Match question/completion identities across seeds, without equating their RNG seeds.
    for key in generation[1:]:
        _align(indexed[generation[0]], indexed[key])

    job_effects, questions = [], {}
    for key, job in sorted(selected.items()):
        intact = indexed[intact_jobs[(job["checkpoint"], job["seed"])]] if job["kind"] == "generation" else None
        rows = _job_questions(job, indexed[key], intact)
        questions[key] = rows
        job_effects.append({"job_id": key, "kind": job["kind"], "checkpoint": job["checkpoint"],
                           **_condition_metadata(_condition(job)),
                           **({"seed": job["seed"]} if job["kind"] == "generation" else {}),
                           "endpoint": "mean_logp" if job["kind"] == "fixed" else "mean_reward",
                           "effects": _effects(rows, "effect", draws, seed), "question_records": rows})
    generation_effects, aggregated = [], {}
    for (checkpoint, condition), group in sorted(generation_groups.items(), key=lambda item: str(item[0])):
        rows = _question_average([row for eval_seed in sorted(group) for row in questions[group[eval_seed]]])
        aggregated[(checkpoint, condition)] = rows
        generation_effects.append({"checkpoint": checkpoint, **_condition_metadata(condition),
                                   "seeds": sorted(group), "endpoint": "mean_reward",
                                   "effects": _effects(rows, "effect", draws, seed), "question_records": rows})

    fixed_groups = defaultdict(dict)
    for key in fixed:
        job = selected[key]
        condition = _condition(job)
        if condition in fixed_groups[job["checkpoint"]]:
            raise ValueError("duplicate fixed checkpoint/condition jobs")
        fixed_groups[job["checkpoint"]][condition] = questions[key]
    gen_by_checkpoint = defaultdict(dict)
    for (checkpoint, condition), rows in aggregated.items():
        gen_by_checkpoint[checkpoint][condition] = rows
    interactions, unpaired, contrast_ids = [], [], set()
    contrasts = plan.get("contrasts", [])
    if not isinstance(contrasts, list):
        raise ValueError("contrasts must be a list")
    for contrast in contrasts:
        if not isinstance(contrast, dict):
            raise ValueError("contrasts must contain objects")
        contrast_id = _identifier(contrast.get("id"), "contrast id")
        if contrast_id in contrast_ids:
            raise ValueError("duplicate contrast id")
        contrast_ids.add(contrast_id)
        left, right = contrast.get("left"), contrast.get("right")
        checkpoints = {job["checkpoint"] for job in selected.values()}
        if left not in checkpoints or right not in checkpoints or left == right:
            raise ValueError("contrast requires two distinct planned checkpoints")
        for kind, groups in (("fixed", fixed_groups), ("generation", gen_by_checkpoint)):
            if left not in groups and right not in groups:
                continue
            if left not in groups or right not in groups:
                raise ValueError("contrast is missing a checkpoint endpoint")
            conditions = groups[left].keys() | groups[right].keys()
            for condition in sorted(conditions, key=str):
                metadata = {"contrast_id": contrast_id, "kind": kind, "left": left, "right": right,
                            **_condition_metadata(condition)}
                if condition[-1] is not None or condition[0].startswith("restore"):
                    unpaired.append({**metadata, "reason": "donor-specific restoration is reported per job; no symmetric interaction"})
                    continue
                if condition not in groups[left] or condition not in groups[right]:
                    raise ValueError("contrast condition matrix is incomplete")
                if kind == "generation":
                    left_jobs = generation_groups[(left, condition)]
                    right_jobs = generation_groups[(right, condition)]
                    if left_jobs.keys() != right_jobs.keys():
                        raise ValueError("contrast generation seeds differ")
                    for eval_seed in left_jobs:
                        _align(indexed[left_jobs[eval_seed]], indexed[right_jobs[eval_seed]], seeds=True)
                right_rows = {row["sample_id"]: row for row in groups[right][condition]}
                rows = []
                for row in groups[left][condition]:
                    other = right_rows[row["sample_id"]]
                    intact_effect = row["baseline"] - other["baseline"]
                    changed_effect = row["changed"] - other["changed"]
                    rows.append({"sample_id": row["sample_id"], "difficulty_initial": row["difficulty_initial"],
                                 "intact_contrast": intact_effect, "intervened_contrast": changed_effect,
                                 "difference_in_differences": intact_effect - changed_effect})
                interactions.append({**metadata, "endpoint": "mean_logp" if kind == "fixed" else "mean_reward",
                                     **{name: _effects(rows, name, draws, seed) for name in
                                        ("intact_contrast", "intervened_contrast", "difference_in_differences")},
                                     "question_records": rows})
    return {"schema_version": 1, "plan_id": plan_id,
            "bootstrap": {"draws": draws, "seed": seed, "unit": "question", "confidence": .95,
                          "method": "paired percentile bootstrap after within-question response and eval-seed averaging"},
            "job_effects": job_effects, "generation_effects": generation_effects,
            "interactions": interactions, "unpaired_conditions": unpaired,
            "interpretation": "evaluation-time feature dependence; not a unique training mediator"}
