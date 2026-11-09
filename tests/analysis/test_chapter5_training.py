from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from xrl_analysis.chapter5.training import build_training_jobs, calibration_gate
from xrl_analysis.mechanisms.__main__ import parser


@pytest.fixture
def criteria():
    return {"min_groups": 2, "min_informative_groups": 2, "signal_floor": 1e-6,
            "min_sign_agreement": 1., "absolute_tolerance": 1e-3, "relative_tolerance": .05}


@pytest.fixture
def inputs(tmp_path, criteria):
    prompts = tmp_path / "prompts with spaces;literal.jsonl"
    prompts.write_text('\n'.join(json.dumps({"sample_id": sample}) for sample in ("q0", "q1")) + '\n')
    shared = {key: str(tmp_path / key) for key in
              ("bank", "dictionary", "target", "mechanism_config", "tokenizer", "reference")}
    shared.update(device="cpu", max_length=512)
    spec = {"anchor": str(tmp_path / "common-anchor"), "screening_report": str(tmp_path / "score.json"),
            "calibration_groups": str(tmp_path / "fresh-groups"), "steps": 4, "doses": [1, 2],
            "calibration_criteria": criteria,
            "branches": [{"id": condition, "condition": condition, "prompts": str(prompts),
                          "prompt_id": "q0", "seed": 42}
                         for condition in ("total", "task-zero", "no-update")]}
    return spec, shared, tmp_path / "planned-run"


def _report():
    records = []
    for index, sign in enumerate((1, -1)):
        branches = {name: {"predicted": sign * value, "observed": sign * value,
                           "absolute_error": 0., "update_norm": .1,
                           "losses": {"task": .2, "kl": .01}, "local_sgd_predicted": sign * value}
                    for name, value in (("total", .1), ("task_zero", .02))}
        branches["task_conditional"] = {key: branches["total"][key] - branches["task_zero"][key]
                                         for key in ("predicted", "observed")}
        records.append({"group_id": f"g{index}", "sample_id": f"q{index}",
                        "rollout_seed": 123 + index, "branches": branches})
    return {"baseline": 1., "records": records, "summary": {"passed": False}}


def test_jobs_parse_with_real_cli_and_share_anchor(inputs):
    spec, shared, root = inputs
    jobs, checkpoints = build_training_jobs(spec, shared, root)
    assert [job["kind"] for job in jobs] == ["calibration", "train", "train", "train"]
    parsed = [parser().parse_args(job["argv"]) for job in jobs]
    assert {args.model for args in parsed} == {spec["anchor"]}
    assert {args.config for args in parsed} == {shared["mechanism_config"]}
    assert all(args.optimizer_state is None for args in parsed)
    assert all(args.restart_optimizer_state is None for args in parsed[1:])
    assert {args.seed for args in parsed[1:]} == {42}
    assert parsed[0].groups == spec["calibration_groups"]
    assert parsed[0].screening_report == spec["screening_report"]
    assert all(job["module"] == "xrl_analysis.mechanisms" for job in jobs)
    assert all(job["dependencies"] == [jobs[0]["job_id"]] for job in jobs[1:])
    assert all(args.prompts == spec["branches"][0]["prompts"] for args in parsed[1:])
    assert not root.exists(), "planning must not create or mutate artifacts"
    assert len(checkpoints) == 12  # requested 1,2 plus the runner's mandatory 0,4


def test_common_optimizer_restart_is_not_continuation(inputs, tmp_path):
    spec, shared, root = inputs
    spec["optimizer_state"] = str(tmp_path / "common-moments")
    jobs, _ = build_training_jobs(spec, shared, root)
    calibration, *branches = [parser().parse_args(job["argv"]) for job in jobs]
    assert calibration.optimizer_state == spec["optimizer_state"]
    assert all(args.optimizer_state is None for args in branches)
    assert all(args.restart_optimizer_state == spec["optimizer_state"] for args in branches)


def test_checkpoints_match_runner_layout_and_no_update_steps(inputs):
    spec, shared, root = inputs
    jobs, checkpoints = build_training_jobs(spec, shared, root)
    outputs = {job["job_id"]: Path(job["output"]) for job in jobs}
    for checkpoint in checkpoints:
        step = checkpoint["trainer_step"]
        branch = outputs[checkpoint["dependencies"][0]]
        assert Path(checkpoint["model"]) == branch / f"step_{step}" / "model"
        assert Path(checkpoint["optimizer_state"]) == branch / f"step_{step}" / "optimizer"
        assert checkpoint["kind"] == "rl"
        assert checkpoint["seed"] == 42
        assert checkpoint["optimizer_steps"] == (0 if checkpoint["arm"] == "no-update" else step)
    assert {cp["arm"] for cp in checkpoints if cp["trainer_step"] == 0} == {"total", "task-zero", "no-update"}


def test_planned_no_update_checkpoints_exist_after_real_cpu_runner(inputs):
    import torch
    from safetensors.torch import save_file

    from xrl_analysis.mechanisms.contracts import LossContract
    from xrl_analysis.mechanisms.rollout import SamplingSpec
    from xrl_analysis.mechanisms.runner import run_branch
    from xrl_analysis.mechanisms.updates import OptimizerSpec

    class TinyScalar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([2.]))

        def save_pretrained(self, path, *, safe_serialization):
            assert safe_serialization
            Path(path).mkdir()
            save_file(self.state_dict(), str(Path(path) / "model.safetensors"))

    spec, shared, root = inputs
    spec["branches"] = [spec["branches"][2]]
    jobs, checkpoints = build_training_jobs(spec, shared, root)
    args = parser().parse_args(jobs[1]["argv"])
    model = TinyScalar()
    named = dict(model.named_parameters())
    optimizer_spec = OptimizerSpec(kind="sgd")
    target = SimpleNamespace(definition={"target_id": "tiny-test-target"},
                             value=lambda actor, max_length: {"value": float(actor.weight.detach()[0])})
    prompts = [{"sample_id": "q0", "family_id": "q0", "tokenizer_id": "tiny", "ground_truth": "2",
                "difficulty_initial": "easy", "prompt_ids": [1, 2]}]
    run = run_branch(model, None, optimizer_spec.build(named), named, prompts,
                     [[args.prompt_id] for _ in range(args.steps)], LossContract(), optimizer_spec,
                     SamplingSpec(max_length=512, max_new_tokens=16), target, None, None, args.output,
                     actor_id="tiny-anchor", reference_id="tiny-reference", seed=args.seed,
                     condition=args.condition, doses=args.doses)
    assert run["attempted_steps"] == 4
    assert run["optimizer_steps"] == run["generated_tokens"] == 0
    assert float(model.weight.detach()[0]) == 2.
    for checkpoint in checkpoints:
        assert (Path(checkpoint["model"]) / "model.safetensors").is_file()
        actual = json.loads(Path(checkpoint["measurement"]).read_text())
        assert actual["attempted_steps"] == checkpoint["trainer_step"]
        assert actual["optimizer_steps"] == checkpoint["optimizer_steps"] == 0


def test_schedule_and_weights_are_valid_cli_files(inputs, tmp_path):
    spec, shared, root = inputs
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps([["q0", "q1"]] * 4))
    weights = tmp_path / "weights.json"
    weights.write_text(json.dumps({"q0": .5, "q1": 0.}))
    for branch in spec["branches"]:
        del branch["prompt_id"]
        branch.update(schedule=str(schedule), task_weights=str(weights))
    jobs, _ = build_training_jobs(spec, shared, root)
    for job in jobs[1:]:
        args = parser().parse_args(job["argv"])
        assert args.schedule == str(schedule)
        assert args.task_weights == str(weights)
        assert args.steps == 4


@pytest.mark.parametrize("branch_id", ["../escape", "/absolute", "bad/name", "bad\\name", "..", "a.b", "a;echo"])
def test_branch_ids_cannot_escape_or_inject(inputs, branch_id):
    spec, shared, root = inputs
    spec["branches"][0]["id"] = branch_id
    with pytest.raises(ValueError, match="branch id"):
        build_training_jobs(spec, shared, root)


def test_symlink_cannot_redirect_branch_output(inputs, tmp_path):
    spec, shared, root = inputs
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "training").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        build_training_jobs(spec, shared, root)


@pytest.mark.parametrize("key,value", [("seed", -1), ("seed", True), ("condition", "all"),
                                      ("prompt_id", "unknown"), ("anchor", "other-model")])
def test_invalid_branch_configuration_fails(inputs, key, value):
    spec, shared, root = inputs
    spec["branches"][0][key] = value
    with pytest.raises(ValueError):
        build_training_jobs(spec, shared, root)


@pytest.mark.parametrize("key,value", [("steps", 0), ("steps", True), ("doses", [0, 5]),
                                      ("doses", [-1]), ("doses", [True]), ("doses", [1, 1]),
                                      ("doses", [])])
def test_invalid_steps_and_doses_fail(inputs, key, value):
    spec, shared, root = inputs
    spec[key] = value
    with pytest.raises(ValueError):
        build_training_jobs(spec, shared, root)


def test_budget_mismatch_in_each_slot_fails_even_when_totals_match(inputs, tmp_path):
    spec, shared, root = inputs
    for index, branch in enumerate(spec["branches"]):
        schedule = tmp_path / f"schedule{index}.json"
        rows = [["q0", "q1"], ["q0"], ["q0"], ["q0"]]
        if index:
            rows.reverse()
        schedule.write_text(json.dumps(rows))
        del branch["prompt_id"]
        branch["schedule"] = str(schedule)
    with pytest.raises(ValueError, match="slot budgets"):
        build_training_jobs(spec, shared, root)


def test_schedule_length_and_unknown_ids_fail(inputs, tmp_path):
    spec, shared, root = inputs
    schedule = tmp_path / "schedule.json"
    branch = spec["branches"][0]
    del branch["prompt_id"]
    branch["schedule"] = str(schedule)
    schedule.write_text(json.dumps([["q0"]]))
    with pytest.raises(ValueError, match="length"):
        build_training_jobs(spec, shared, root)
    schedule.write_text(json.dumps([["missing"]] * 4))
    with pytest.raises(ValueError, match="known prompt"):
        build_training_jobs(spec, shared, root)


@pytest.mark.parametrize("weights", [{"missing": 1}, {"q0": float("nan")}, {"q0": -1}, {"q0": True}])
def test_weights_must_be_known_finite_nonnegative(inputs, tmp_path, weights):
    spec, shared, root = inputs
    path = tmp_path / "weights.json"
    path.write_text(json.dumps(weights))
    spec["branches"][0]["task_weights"] = str(path)
    with pytest.raises(ValueError):
        build_training_jobs(spec, shared, root)


def test_branch_ids_are_unique_on_case_insensitive_filesystems(inputs):
    spec, shared, root = inputs
    spec["branches"][1]["id"] = "TOTAL"
    with pytest.raises(ValueError, match="unique"):
        build_training_jobs(spec, shared, root)


def test_gate_recomputes_paired_metrics_instead_of_trusting_summary(criteria):
    result = calibration_gate(_report(), criteria)
    assert result["passed"]
    assert result["branches"]["total"]["sign_agreement"] == 1
    assert result["branches"]["task_zero"]["magnitude_pass_count"] == 2


@pytest.mark.parametrize("criteria", [None, {}, {"min_groups": 2}])
def test_no_implicit_scientific_gate_defaults(criteria):
    result = calibration_gate(_report(), criteria)
    assert not result["passed"]
    assert "explicitly" in result["errors"][0]


def test_invalid_gate_thresholds_fail_closed(criteria):
    for key, value in (("relative_tolerance", float("nan")), ("absolute_tolerance", -1),
                       ("min_groups", True), ("min_sign_agreement", 1.1)):
        changed = dict(criteria, **{key: value})
        assert not calibration_gate(_report(), changed)["passed"]


@pytest.mark.parametrize("corruption", ["missing", "nan", "nested_nan", "duplicate", "derived", "error"])
def test_incomplete_nonfinite_or_inconsistent_reports_fail(criteria, corruption):
    report = _report()
    branches = report["records"][0]["branches"]
    if corruption == "missing":
        del branches["task_zero"]
    elif corruption == "nan":
        branches["total"]["predicted"] = float("nan")
    elif corruption == "nested_nan":
        branches["total"]["losses"]["kl"] = float("inf")
    elif corruption == "duplicate":
        report["records"][1]["group_id"] = report["records"][0]["group_id"]
    elif corruption == "derived":
        branches["task_conditional"]["observed"] = 0.
    elif corruption == "error":
        branches["total"]["absolute_error"] = 1.
    assert not calibration_gate(report, criteria)["passed"]


def test_gate_can_fail_direction_independently_of_magnitude(criteria):
    report = _report()
    branch = report["records"][0]["branches"]["total"]
    branch.update(observed=-branch["predicted"], absolute_error=.2)
    del report["records"][0]["branches"]["task_conditional"]
    criteria["absolute_tolerance"] = 1.
    result = calibration_gate(report, criteria)
    assert not result["passed"]
    assert any("sign agreement" in error for error in result["errors"])
    assert result["branches"]["total"]["magnitude_pass_count"] == 2


def test_gate_can_fail_magnitude_with_all_signs_matching(criteria):
    report = _report()
    branch = report["records"][0]["branches"]["total"]
    branch.update(predicted=.3, absolute_error=abs(.3 - branch["observed"]))
    del report["records"][0]["branches"]["task_conditional"]
    result = calibration_gate(report, criteria)
    assert not result["passed"]
    assert result["branches"]["total"]["sign_agreement"] == 1.
    assert any("magnitude" in error for error in result["errors"])


def test_zero_signal_is_not_direction_evidence_without_explicit_criteria(criteria):
    report = _report()
    for record in report["records"]:
        record["branches"]["task_zero"].update(predicted=0., observed=0., update_norm=0.)
        del record["branches"]["task_conditional"]
    assert not calibration_gate(report, criteria)["passed"]
    criteria["min_informative_groups"] = {"total": 2, "task_zero": 0}
    result = calibration_gate(report, criteria)
    assert result["passed"]
    assert not result["branches"]["task_zero"]["direction_evaluated"]
    assert result["branches"]["task_zero"]["sign_agreement"] is None


def test_small_group_count_does_not_pass_even_with_perfect_predictions(criteria):
    report = _report()
    report["records"].pop()
    result = calibration_gate(report, criteria)
    assert not result["passed"]
    assert any("min_groups" in error for error in result["errors"])


def test_builder_requires_explicit_gate_criteria(inputs):
    spec, shared, root = inputs
    del spec["calibration_criteria"]
    with pytest.raises(ValueError, match="explicitly"):
        build_training_jobs(spec, shared, root)
