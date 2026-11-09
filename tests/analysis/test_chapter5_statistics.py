from __future__ import annotations

import copy
import math

import pytest

from xrl_analysis.chapter5.statistics import summarize


def job(name, checkpoint="rl", *, kind="fixed", condition="scale-0", seed=None, donor=None):
    intact = condition in ("intact", "noop")
    result = {"job_id": name, "kind": kind, "checkpoint": checkpoint, "condition": condition,
              "feature_set": "none" if intact else "target", "features": [] if intact else [17],
              "scale": 1. if intact or donor else 0.}
    if seed is not None:
        result["seed"] = seed
    if donor:
        result["donor"] = donor
    return result


def fixed_result(baselines=(-4., -4., -2.), effects=(2., 4., -1.)):
    return {"records": [{"sample_id": sample, "response_id": response, "difficulty_initial": difficulty,
                          "baseline_mean_logp": baseline, "changed_mean_logp": baseline + effect,
                          "delta_ce": -effect}
                         for (sample, response, difficulty), baseline, effect in zip(
                             [("q1", "r1", "hard"), ("q1", "r2", "hard"), ("q2", "r3", "easy")], baselines, effects)]}


def generation_result(seed, rewards):
    return {"seed": seed, "records": [
        {"sample_id": sample, "sample_index": index, "seed": 100 * seed + index + (0 if sample == "q1" else 10),
         "difficulty_initial": "hard" if sample == "q1" else "easy", "reward": reward,
         "response_ids": [4, 5, 6]}
        for sample, values in rewards.items() for index, reward in enumerate(values)]}


def envelope(plan, jobs_and_results):
    return [{"plan_id": plan["plan_id"], "job": j, "result": result} for j, result in jobs_and_results]


def fixed_fixture():
    jobs = [job("rl"), job("base", "base")]
    plan = {"plan_id": "frozen", "jobs": jobs, "contrasts": [{"id": "rl-base", "left": "rl", "right": "base"}]}
    return plan, envelope(plan, [(jobs[0], fixed_result()),
                                 (jobs[1], fixed_result((-5., -5., -3.), (1., 1., 0.)))])


def generation_fixture():
    jobs, pairs = [], []
    for checkpoint in ("rl", "base"):
        for seed in (3, 7):
            for condition in ("intact", "scale-0"):
                j = job(f"{checkpoint}-{seed}-{condition}", checkpoint, kind="generation", condition=condition, seed=seed)
                # Unequal completion counts test that q1 is not counted twice.
                if checkpoint == "base":
                    rewards = {"q1": [0., 0.], "q2": [0.]}
                elif condition == "intact":
                    rewards = {"q1": [1., 1.], "q2": [1.]}
                elif seed == 3:
                    rewards = {"q1": [0., 0.], "q2": [1.]}
                else:
                    rewards = {"q1": [1., 1.], "q2": [1.]}
                jobs.append(j)
                pairs.append((j, generation_result(seed, rewards)))
    plan = {"plan_id": "frozen", "jobs": jobs, "contrasts": [{"id": "rl-base", "left": "rl", "right": "base"}]}
    return plan, envelope(plan, pairs)


def test_fixed_question_weighting_and_analytic_did():
    plan, reports = fixed_fixture()
    result = summarize(plan, reports, draws=1000)
    rl = next(item for item in result["job_effects"] if item["checkpoint"] == "rl")
    # q1=(2+4)/2=3, q2=-1; overall is 1, not response-average 5/3.
    assert rl["effects"]["overall"]["mean"] == 1.
    assert rl["effects"]["overall"]["ci95"] == [-1., 3.]
    assert rl["effects"]["overall"]["questions"] == 2
    assert rl["effects"]["by_difficulty"]["hard"]["mean"] == 3.
    assert rl["effects"]["by_difficulty"]["hard"]["ci_degenerate_single_question"]
    interaction = result["interactions"][0]
    assert interaction["intact_contrast"]["overall"]["mean"] == 1.
    # Intervened RL-base is (3, 0); DID is (-2, 1), mean -.5.
    assert interaction["intervened_contrast"]["overall"]["mean"] == 1.5
    assert interaction["difference_in_differences"]["overall"]["mean"] == -.5
    assert interaction["difference_in_differences"]["overall"]["ci95"] == [-2., 1.]


def test_generation_seeds_are_averaged_within_question_before_bootstrap():
    plan, reports = generation_fixture()
    result = summarize(plan, reports, draws=1000)
    effect = next(item for item in result["generation_effects"]
                  if item["checkpoint"] == "rl" and item["condition"] == "scale-0")
    assert effect["seeds"] == [3, 7]
    assert effect["effects"]["overall"]["questions"] == 2
    assert effect["effects"]["overall"]["mean"] == -.25
    assert effect["effects"]["overall"]["ci95"] == [-.5, 0.]
    interaction = next(item for item in result["interactions"] if item["condition"] == "scale-0")
    assert interaction["intact_contrast"]["overall"]["mean"] == 1.
    assert interaction["intervened_contrast"]["overall"]["mean"] == .75
    assert interaction["difference_in_differences"]["overall"]["mean"] == .25
    assert interaction["difference_in_differences"]["overall"]["ci95"] == [0., .5]


def test_seeded_summary_is_reproducible_and_input_order_invariant():
    plan, reports = generation_fixture()
    original = copy.deepcopy((plan, reports))
    expected = summarize(plan, reports, draws=111, seed=13)
    assert (plan, reports) == original
    plan["jobs"].reverse()
    reports.reverse()
    for report in reports:
        report["result"]["records"].reverse()
    assert summarize(plan, reports, draws=111, seed=13) == expected


@pytest.mark.parametrize("field", ["baseline_mean_logp", "changed_mean_logp", "delta_ce"])
def test_nonfinite_fixed_values_rejected(field):
    plan, reports = fixed_fixture()
    reports[0]["result"]["records"][0][field] = math.nan
    with pytest.raises(ValueError, match="finite"):
        summarize(plan, reports)


def test_nonfinite_generation_reward_rejected():
    plan, reports = generation_fixture()
    reports[0]["result"]["records"][0]["reward"] = math.inf
    with pytest.raises(ValueError, match="finite"):
        summarize(plan, reports)


@pytest.mark.parametrize("kind", ["fixed", "generation"])
def test_duplicate_and_missing_record_pairs_rejected(kind):
    fixture = fixed_fixture if kind == "fixed" else generation_fixture
    plan, reports = fixture()
    reports[0]["result"]["records"].append(copy.deepcopy(reports[0]["result"]["records"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        summarize(plan, reports)
    plan, reports = fixture()
    reports[0]["result"]["records"].pop()
    with pytest.raises(ValueError, match="paired"):
        summarize(plan, reports)


@pytest.mark.parametrize("field,value", [("sample_id", "wrong"), ("difficulty_initial", "wrong")])
def test_fixed_pair_identity_mismatch_rejected(field, value):
    plan, reports = fixed_fixture()
    reports[0]["result"]["records"][2][field] = value
    with pytest.raises(ValueError, match="paired"):
        summarize(plan, reports)


def test_incomplete_job_coverage_and_duplicate_reports_rejected():
    plan, reports = fixed_fixture()
    with pytest.raises(ValueError, match="missing planned"):
        summarize(plan, reports[:1])
    with pytest.raises(ValueError, match="duplicate job report"):
        summarize(plan, reports + reports[:1])


def test_report_plan_and_job_metadata_must_match():
    plan, reports = fixed_fixture()
    reports[0]["plan_id"] = "other"
    with pytest.raises(ValueError, match="plan_id"):
        summarize(plan, reports)
    plan, reports = fixed_fixture()
    reports[0]["job"] = {**reports[0]["job"], "features": [18]}
    with pytest.raises(ValueError, match="frozen plan"):
        summarize(plan, reports)


def test_delta_ce_sign_consistency_and_result_feature_contract():
    plan, reports = fixed_fixture()
    reports[0]["result"]["records"][0]["delta_ce"] = 2.
    with pytest.raises(ValueError, match="delta_ce"):
        summarize(plan, reports)
    plan, reports = fixed_fixture()
    reports[0]["result"]["features"] = [19]
    with pytest.raises(ValueError, match="features"):
        summarize(plan, reports)


def test_generation_requires_both_planned_and_record_seeds():
    plan, reports = generation_fixture()
    del reports[0]["result"]["records"][0]["seed"]
    with pytest.raises(ValueError, match="record seed"):
        summarize(plan, reports)
    plan, reports = generation_fixture()
    del plan["jobs"][0]["seed"]
    with pytest.raises(ValueError, match="planned generation seed"):
        summarize(plan, reports)
    plan, reports = generation_fixture()
    reports[0]["result"]["seed"] = 123
    with pytest.raises(ValueError, match="result seed"):
        summarize(plan, reports)


def test_generation_rng_pairing_mismatch_rejected():
    plan, reports = generation_fixture()
    reports[1]["result"]["records"][0]["seed"] += 1
    with pytest.raises(ValueError, match="record seed mismatch"):
        summarize(plan, reports)


def test_generation_missing_intact_and_missing_seed_condition_rejected():
    plan, reports = generation_fixture()
    # Remove an intact job from both plan and reports: coverage alone would pass.
    removed = plan["jobs"].pop(0)["job_id"]
    reports = [report for report in reports if report["job"]["job_id"] != removed]
    with pytest.raises(ValueError, match="lacks.*intact"):
        summarize(plan, reports)
    plan, reports = generation_fixture()
    removed = plan["jobs"].pop(3)["job_id"]
    reports = [report for report in reports if report["job"]["job_id"] != removed]
    with pytest.raises(ValueError, match="missing evaluation seed"):
        summarize(plan, reports)


def test_generation_samples_per_prompt_must_be_complete():
    plan, reports = generation_fixture()
    reports[0]["result"]["samples_per_prompt"] = 2
    with pytest.raises(ValueError, match="samples_per_prompt"):
        summarize(plan, reports)


def test_asymmetric_restore_is_reported_without_fabricated_interaction():
    plan, reports = fixed_fixture()
    restore = job("restore", condition="restore-base", donor="base")
    plan["jobs"].append(restore)
    reports.extend(envelope(plan, [(restore, fixed_result(effects=(-1., -1., -1.)))]))
    result = summarize(plan, reports, draws=20)
    assert len(result["job_effects"]) == 3
    assert len(result["interactions"]) == 1
    assert result["unpaired_conditions"][0]["donor"] == "base"


def test_calibration_and_training_jobs_need_no_endpoint_reports():
    plan, reports = fixed_fixture()
    plan["jobs"].extend([{"job_id": "train", "kind": "train"}, {"job_id": "calibrate", "kind": "calibration"}])
    assert len(summarize(plan, reports, draws=20)["job_effects"]) == 2


def test_fixed_condition_baselines_must_be_identical():
    plan, reports = fixed_fixture()
    other = job("rl-other", condition="scale-0p5")
    other["scale"] = .5
    plan["jobs"].append(other)
    reports.extend(envelope(plan, [(other, fixed_result(baselines=(-3., -4., -2.)))]))
    with pytest.raises(ValueError, match="baseline changes"):
        summarize(plan, reports)


def test_incomplete_checkpoint_condition_matrix_rejected():
    plan, reports = fixed_fixture()
    other = job("rl-other", condition="scale-0p5")
    other["scale"] = .5
    plan["jobs"].append(other)
    reports.extend(envelope(plan, [(other, fixed_result())]))
    with pytest.raises(ValueError, match="matrix is incomplete"):
        summarize(plan, reports)


def test_cross_checkpoint_generation_seeds_must_match():
    plan, reports = generation_fixture()
    for report in reports:
        if report["job"]["checkpoint"] == "base" and report["job"]["seed"] == 7:
            report["job"]["seed"] = 9
            report["result"]["seed"] = 9
            for row in report["result"]["records"]:
                row["seed"] += 200
    with pytest.raises(ValueError, match="contrast generation seeds differ"):
        summarize(plan, reports)


def test_fixed_bank_and_dictionary_metadata_must_match():
    plan, reports = fixed_fixture()
    reports[0]["result"]["dictionary_id"] = "shared"
    reports[1]["result"]["dictionary_id"] = "different"
    with pytest.raises(ValueError, match="dictionary_id mismatch"):
        summarize(plan, reports)


def test_generation_without_difficulty_is_explicitly_unknown():
    plan, reports = generation_fixture()
    for report in reports:
        for row in report["result"]["records"]:
            del row["difficulty_initial"]
    result = summarize(plan, reports, draws=20)
    assert set(result["generation_effects"][0]["effects"]["by_difficulty"]) == {"unknown"}


def test_duplicate_planned_jobs_and_invalid_bootstrap_arguments():
    plan, reports = fixed_fixture()
    plan["jobs"].append(copy.deepcopy(plan["jobs"][0]))
    with pytest.raises(ValueError, match="duplicate planned"):
        summarize(plan, reports)
    plan, reports = fixed_fixture()
    with pytest.raises(ValueError, match="positive integer"):
        summarize(plan, reports, draws=0)
    with pytest.raises(ValueError, match="nonnegative integer"):
        summarize(plan, reports, seed=-1)
