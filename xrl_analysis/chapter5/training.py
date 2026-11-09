"""Plan matched controlled restarts and check explicitly configured calibration gates.

Planning is read-only. Jobs are argument vectors for the existing mechanisms CLI;
the orchestrator must pass the calibration gate before executing a training job.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

_CONDITIONS = {"total", "task-zero", "no-update"}
_CALIBRATION_BRANCHES = ("total", "task_zero")
_CRITERIA = {
    "min_groups", "min_informative_groups", "signal_floor", "min_sign_agreement",
    "absolute_tolerance", "relative_tolerance",
}


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "\x00\r\n"):
        raise ValueError(f"{name} must be a nonempty single-line string")
    return value


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value, name, minimum=None, maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric data")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f"{name} is outside its allowed range")
    return value


def _path(value, name):
    return Path(_text(value, name)).expanduser().resolve()


def _destination(root, *parts):
    result = root.joinpath(*parts).resolve()
    # COSEC: pre-existing symlinks must not redirect branch outputs outside the run root.
    if not result.is_relative_to(root):
        raise ValueError("training output escapes output_root")
    return result


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read JSON input {path}: {error}") from error


def _prompt_ids(path):
    result = set()
    try:
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("prompt rows must be objects")
                sample = _text(row.get("sample_id"), "prompt sample_id")
                if sample in result:
                    raise ValueError("prompt sample_id must be unique")
                result.add(sample)
    except (OSError, ValueError) as error:
        raise ValueError(f"invalid prompts input {path}: {error}") from error
    if not result:
        raise ValueError("prompts must contain at least one sample")
    return result


def _validated_criteria(criteria):
    if not isinstance(criteria, dict) or set(criteria) != _CRITERIA:
        raise ValueError("calibration criteria must explicitly provide exactly: " + ", ".join(sorted(_CRITERIA)))
    _integer(criteria["min_groups"], "min_groups", 1)
    for key in ("signal_floor", "absolute_tolerance", "relative_tolerance"):
        _number(criteria[key], key, 0)
    _number(criteria["min_sign_agreement"], "min_sign_agreement", 0, 1)
    informative = criteria["min_informative_groups"]
    if isinstance(informative, dict):
        if set(informative) != set(_CALIBRATION_BRANCHES):
            raise ValueError("min_informative_groups mapping requires total and task_zero")
        for branch, count in informative.items():
            _integer(count, f"min_informative_groups.{branch}")
    else:
        _integer(informative, "min_informative_groups")
    return criteria


def build_training_jobs(spec: dict, shared: dict, output_root: Path) -> tuple[list, list]:
    """Build calibration then independent branches with identical slot budgets.

    ``schedule`` and ``task_weights`` are JSON file paths. ``prompt_id`` selects
    one slot per step. ``steps`` is a positive number of scheduled attempts;
    no-update controls execute no optimizer updates. The runner always saves
    step 0 and the final step, which are included in returned checkpoints.
    Input hashes, complete prompt contracts and artifact provenance are checked
    by the orchestrator and the mechanisms CLI, respectively.
    """
    if not isinstance(spec, dict) or not isinstance(shared, dict):
        raise ValueError("training spec and shared inputs must be objects")
    allowed = {"anchor", "optimizer_state", "screening_report", "calibration_groups",
               "steps", "doses", "branches", "calibration_criteria"}
    if set(spec) - allowed:
        raise ValueError("unknown training spec fields: " + ", ".join(sorted(set(spec) - allowed)))
    _validated_criteria(spec.get("calibration_criteria"))
    anchor = _path(spec.get("anchor"), "anchor")
    steps = _integer(spec.get("steps"), "steps", 1)
    doses = spec.get("doses")
    if not isinstance(doses, list) or not doses:
        raise ValueError("doses must be a nonempty list")
    for dose in doses:
        if _integer(dose, "dose") > steps:
            raise ValueError("dose cannot exceed scheduled steps")
    if len(set(doses)) != len(doses):
        raise ValueError("doses must be unique")
    doses = sorted({0, steps, *doses})
    root = Path(output_root).expanduser().resolve()
    common = ["--model", str(anchor)]
    for key in ("bank", "dictionary", "target"):
        common += ["--" + key, str(_path(shared.get(key), key))]
    common += ["--config", str(_path(shared.get("mechanism_config"), "mechanism_config")),
               "--device", _text(shared.get("device"), "device"),
               "--max-length", str(_integer(shared.get("max_length"), "max_length", 1))]
    state = _path(spec["optimizer_state"], "optimizer_state") if spec.get("optimizer_state") is not None else None
    calibration_output = _destination(root, "training", "calibration.json")
    calibration_args = ["calibrate", *common,
                        "--screening-report", str(_path(spec.get("screening_report"), "screening_report")),
                        "--groups", str(_path(spec.get("calibration_groups"), "calibration_groups")),
                        "--output", str(calibration_output)]
    if state is not None:
        calibration_args += ["--optimizer-state", str(state)]
    calibration_id = "training-calibration"
    jobs = [{"job_id": calibration_id, "kind": "calibration", "module": "xrl_analysis.mechanisms",
             "argv": calibration_args, "dependencies": [], "output": str(calibration_output)}]
    checkpoints = []
    branches = spec.get("branches")
    if not isinstance(branches, list) or not branches:
        raise ValueError("branches must be a nonempty list")
    seen, budget = set(), None
    for branch in branches:
        if not isinstance(branch, dict) or set(branch) - {
            "id", "prompts", "prompt_id", "schedule", "condition", "seed", "task_weights"
        }:
            raise ValueError("invalid branch fields; anchor and optimizer are shared across branches")
        branch_id = _text(branch.get("id"), "branch id")
        # COSEC: IDs become path components and job identifiers; never accept traversal or separators.
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", branch_id) is None:
            raise ValueError("branch id must contain only letters, digits, underscores or hyphens")
        if branch_id.casefold() in seen:
            raise ValueError("branch IDs must be unique, including on case-insensitive filesystems")
        seen.add(branch_id.casefold())
        condition = branch.get("condition")
        if condition not in _CONDITIONS:
            raise ValueError("branch condition must be total, task-zero or no-update")
        seed = _integer(branch.get("seed"), "seed")
        prompts = _path(branch.get("prompts"), "prompts")
        prompt_ids = _prompt_ids(prompts)
        if ("prompt_id" in branch) == ("schedule" in branch):
            raise ValueError("each branch requires exactly one of prompt_id or schedule")
        if "schedule" in branch:
            schedule_path = _path(branch["schedule"], "schedule")
            schedule = _read_json(schedule_path)
            if not isinstance(schedule, list) or len(schedule) != steps:
                raise ValueError("schedule length must equal common steps")
            if any(not isinstance(row, list) or not row or
                   any(not isinstance(sample, str) or sample not in prompt_ids for sample in row)
                   for row in schedule):
                raise ValueError("schedule must contain nonempty slots with known prompt IDs")
            route = ["--schedule", str(schedule_path)]
        else:
            prompt_id = _text(branch["prompt_id"], "prompt_id")
            if prompt_id not in prompt_ids:
                raise ValueError("prompt_id is absent from prompts")
            schedule = [[prompt_id] for _ in range(steps)]
            route = ["--prompt-id=" + prompt_id]
        slots = [len(row) for row in schedule]
        if budget is not None and slots != budget:
            raise ValueError("branches must use identical per-step schedule slot budgets")
        budget = slots
        destination = _destination(root, "training", "branches", branch_id)
        argv = ["run", *common, "--prompts", str(prompts),
                "--tokenizer", str(_path(shared.get("tokenizer"), "tokenizer")),
                "--reference", str(_path(shared.get("reference"), "reference")),
                *route, "--steps", str(steps), "--condition", condition, "--seed", str(seed),
                "--doses", *(str(dose) for dose in doses), "--output", str(destination)]
        if state is not None:
            argv += ["--restart-optimizer-state", str(state)]
        if "task_weights" in branch:
            weights_path = _path(branch["task_weights"], "task_weights")
            weights = _read_json(weights_path)
            if not isinstance(weights, dict) or set(weights) - prompt_ids:
                raise ValueError("task_weights must map known prompt IDs to finite nonnegative weights")
            for key, weight in weights.items():
                _number(weight, f"task_weights.{key}", 0)
            argv += ["--task-weights", str(weights_path)]
        job_id = "train-" + branch_id
        jobs.append({"job_id": job_id, "kind": "train", "module": "xrl_analysis.mechanisms",
                     "argv": argv, "dependencies": [calibration_id], "output": str(destination)})
        for dose in doses:
            checkpoint = _destination(root, "training", "branches", branch_id, f"step_{dose}")
            checkpoints.append({"id": f"{branch_id}-step-{dose}", "kind": "rl", "arm": branch_id,
                                "seed": seed, "trainer_step": dose, "condition": condition,
                                "model": str(checkpoint / "model"),
                                "optimizer_state": str(checkpoint / "optimizer"),
                                "measurement": str(checkpoint / "measurement.json"),
                                "dependencies": [job_id], "anchor": str(anchor),
                                "optimizer_steps": 0 if condition == "no-update" else dose})
    return jobs, checkpoints


def _finite_tree(value, path):
    if type(value) in (int, float) and not math.isfinite(value):
        raise ValueError(f"nonfinite calibration value at {path}")
    if isinstance(value, dict):
        for key, child in value.items():
            _finite_tree(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _finite_tree(child, f"{path}[{index}]")


def calibration_gate(report: dict, criteria: dict) -> dict:
    """Recompute checks from paired records, never trusting report summary flags.

    All six criteria are required. Magnitudes pass only when every paired row
    satisfies ``abs(predicted-observed) <= atol + rtol * abs(observed)``.
    Sign agreement uses rows with both magnitudes strictly above signal_floor.
    A mapping for min_informative_groups permits an explicitly chosen zero for
    a truly null task_zero branch; that branch then reports no direction evidence.
    Passing means these configured checks passed, not a scientific conclusion.
    """
    result = {"passed": False, "errors": [], "branches": {}, "criteria": criteria,
              "scope": "configured finite-update calibration checks; not a scientific significance claim"}
    try:
        criteria = _validated_criteria(criteria)
        if not isinstance(report, dict):
            raise ValueError("calibration report must be an object")
        _number(report.get("baseline"), "baseline")
        records = report.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError("calibration records must be a nonempty list")
        if len(records) < criteria["min_groups"]:
            result["errors"].append("fewer calibration groups than configured min_groups")
        seen = set()
        checked = {branch: [] for branch in _CALIBRATION_BRANCHES}
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("calibration records must be objects")
            group = _text(record.get("group_id"), "calibration group_id")
            if group in seen:
                raise ValueError("duplicate calibration group_id")
            seen.add(group)
            _text(record.get("sample_id"), "calibration sample_id")
            _integer(record.get("rollout_seed"), "calibration rollout_seed")
            branches = record.get("branches")
            if not isinstance(branches, dict) or not set(_CALIBRATION_BRANCHES).issubset(branches):
                raise ValueError(f"group {group} lacks paired total/task_zero branches")
            _finite_tree(branches, f"records.{group}.branches")
            for name in _CALIBRATION_BRANCHES:
                row = branches[name]
                if not isinstance(row, dict):
                    raise ValueError(f"group {group} has an invalid {name} branch")
                predicted = _number(row.get("predicted"), f"{group}.{name}.predicted")
                observed = _number(row.get("observed"), f"{group}.{name}.observed")
                error = _number(row.get("absolute_error"), f"{group}.{name}.absolute_error", 0)
                _number(row.get("update_norm"), f"{group}.{name}.update_norm", 0)
                if not math.isclose(error, abs(predicted - observed), rel_tol=1e-7, abs_tol=1e-15):
                    raise ValueError(f"group {group} has inconsistent {name} absolute_error")
                checked[name].append((predicted, observed))
            if "task_conditional" in branches:
                conditional = branches["task_conditional"]
                if not isinstance(conditional, dict):
                    raise ValueError("task_conditional must be an object")
                for key in ("predicted", "observed"):
                    actual = _number(conditional.get(key), f"{group}.task_conditional.{key}")
                    expected = branches["total"][key] - branches["task_zero"][key]
                    if not math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-15):
                        raise ValueError(f"group {group} has inconsistent task_conditional {key}")
        for name, pairs in checked.items():
            informative = [(x, y) for x, y in pairs if abs(x) > criteria["signal_floor"] and abs(y) > criteria["signal_floor"]]
            agreement = sum((x > 0) == (y > 0) for x, y in informative) / len(informative) if informative else None
            required = criteria["min_informative_groups"]
            required = required[name] if isinstance(required, dict) else required
            magnitude = [abs(x - y) <= criteria["absolute_tolerance"] + criteria["relative_tolerance"] * abs(y)
                         for x, y in pairs]
            result["branches"][name] = {
                "groups": len(pairs), "informative_groups": len(informative), "sign_agreement": agreement,
                "direction_evaluated": bool(informative), "magnitude_pass_count": sum(magnitude),
                "max_absolute_error": max(abs(x - y) for x, y in pairs),
                "max_relative_error": max((abs(x - y) / abs(y) for x, y in pairs
                                           if abs(y) > criteria["signal_floor"]), default=None),
            }
            if len(informative) < required:
                result["errors"].append(f"{name}: insufficient informative calibration groups")
            if agreement is not None and agreement < criteria["min_sign_agreement"]:
                result["errors"].append(f"{name}: sign agreement is below the configured threshold")
            if not all(magnitude):
                result["errors"].append(f"{name}: prediction magnitude is outside configured tolerances")
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        result["errors"].append(str(error))
    result["passed"] = not result["errors"]
    return result
