"""Statistical contracts independent of checkpoint/model execution."""
import json

import numpy as np
import pytest

from xrl_analysis.feature_dynamics.statistics import classify_trajectory, summarize_pair


def _questions(families):
    return [{"sample_id": f"q{i}", "family_id": str(family), "difficulty_initial": "frontier"}
            for i, family in enumerate(families)]


def _state(values, firing=None):
    means = np.asarray(values, dtype=float)
    return {"mean_activation": means,
            "firing_rate": np.full(means.shape, .5) if firing is None else np.asarray(firing, dtype=float)}


def _summary(new, old, **kwargs):
    defaults = {"effect_floor": .1, "min_support": 1}
    defaults.update(kwargs)
    return summarize_pair(new, old, _questions(range(len(new["mean_activation"]))),
                          np.ones(new["mean_activation"].shape[1]), **defaults)


def test_descriptive_pair_has_signed_norm_scaled_support_and_cancellation():
    old = _state([[3, 3, 3], [3, 3, 3]], [[.3, .7, .5], [.3, .7, .5]])
    new = _state([[4, 2, 4], [4, 2, 2]], [[.6, .4, .5], [.6, .4, .5]])
    result = summarize_pair(new, old, _questions(["a", "b"]), [2, 3, 1],
                            effect_floor=.5, min_support=2, top_k=2)
    arrays, summary = result["arrays"], result["summary"]
    np.testing.assert_allclose(arrays["mean_delta"], [2, -3, 0])
    np.testing.assert_allclose(arrays["raw_mean_delta"], [1, -1, 0])
    np.testing.assert_allclose(arrays["mean_abs_delta"], [2, 3, 1])
    np.testing.assert_allclose(arrays["delta_firing"], [.3, -.3, 0])
    np.testing.assert_array_equal(arrays["support"], [2, 2, 2])
    np.testing.assert_array_equal(arrays["classification"], [1, -1, 0])
    assert summary["classification_kind"] == "descriptive_candidate"
    assert summary["top_k_mass"] == pytest.approx(5 / 6)
    assert summary["effective_features"] == pytest.approx(36 / 14)
    assert summary["cancellation_fraction"] == pytest.approx(1 / 6)
    assert np.isnan(arrays["lower"]).all()
    json.dumps(summary, allow_nan=False)


def test_pair_reversal_reverses_signs_but_preserves_absolute_change():
    old = _state([[3, 4], [4, 5], [5, 6]])
    new = _state([[6, 3], [7, 4], [8, 5]])
    forward = _summary(new, old, infer=True, bootstrap_draws=100)
    reverse = _summary(old, new, infer=True, bootstrap_draws=100)
    for key in ("mean_delta", "raw_mean_delta", "delta_firing", "classification"):
        np.testing.assert_array_equal(forward["arrays"][key], -reverse["arrays"][key])
    np.testing.assert_allclose(forward["arrays"]["lower"], -reverse["arrays"]["upper"])
    np.testing.assert_array_equal(forward["arrays"]["mean_abs_delta"], reverse["arrays"]["mean_abs_delta"])


def test_support_threshold_is_integer_question_count_and_floor_is_strict():
    result = _summary(_state([[1, 1], [0, 1]]), _state([[0, 0], [0, 0]]),
                      effect_floor=.5, min_support=2)
    np.testing.assert_array_equal(result["arrays"]["support"], [1, 2])
    np.testing.assert_array_equal(result["arrays"]["support_fraction"], [.5, 1])
    np.testing.assert_array_equal(result["arrays"]["classification"], [0, 1])
    equal = _summary(_state([[.5]]), _state([[0]]), effect_floor=.5)
    assert equal["arrays"]["support"].tolist() == [0]
    assert equal["arrays"]["classification"].tolist() == [0]


@pytest.mark.parametrize("amplitude", [0, 1e-20])
def test_zero_or_numerically_negligible_mass_has_no_concentration_ratio(amplitude):
    result = _summary(_state([[amplitude, 0], [amplitude, 0]]), _state([[0, 0], [0, 0]]))
    for key in ("top_k_mass", "effective_features", "cancellation_fraction"):
        assert result["summary"][key] is None
    json.dumps(result["summary"], allow_nan=False)


def test_family_bootstrap_retains_question_weights_not_equal_family_means():
    values = np.array([[2.], [2.], [2.], [10.]])
    result = summarize_pair(_state(values), _state(np.zeros_like(values)), _questions(["a", "a", "a", "b"]),
                            [1], effect_floor=.01, min_support=1, infer=True, bootstrap_draws=100, seed=17)
    weights = np.random.default_rng(17).multinomial(2, [.5, .5], size=100)
    replicates = (weights @ np.array([6., 10.])) / (weights @ np.array([3., 1.]))
    assert result["arrays"]["mean_delta"].item() == 4
    assert result["arrays"]["bootstrap_standard_error"].item() == pytest.approx(replicates.std(ddof=1))
    assert result["summary"]["families"] == 2
    assert result["summary"]["questions"] == 4


def test_bootstrap_is_chunk_invariant_and_global_simultaneous():
    rng = np.random.default_rng(1)
    values = rng.uniform(0, 10, size=(12, 7))
    old, new = _state(np.full_like(values, 3)), _state(values)
    kwargs = {"effect_floor": .01, "min_support": 1, "infer": True, "bootstrap_draws": 173, "seed": 2}
    questions = _questions(["a"] * 2 + ["b"] * 3 + ["c"] * 2 + ["d"] * 3 + ["e"] * 2)
    small = summarize_pair(new, old, questions, np.ones(7), feature_chunk=1, **kwargs)
    large = summarize_pair(new, old, questions, np.ones(7), feature_chunk=256, **kwargs)
    for key in small["arrays"]:
        np.testing.assert_allclose(small["arrays"][key], large["arrays"][key])
    for feature in range(7):
        single = summarize_pair(_state(values[:, feature:feature + 1]), _state(np.full((12, 1), 3)),
                                questions, [1], **kwargs)
        assert small["arrays"]["lower"][feature] <= single["arrays"]["lower"][0] + 1e-12
        assert small["arrays"]["upper"][feature] >= single["arrays"]["upper"][0] - 1e-12


def test_inference_does_not_reinforce_mean_with_wide_interval():
    result = _summary(_state([[0], [0], [3]]), _state([[0], [0], [0]]), infer=True, bootstrap_draws=200)
    assert result["arrays"]["mean_delta"].item() == 1
    assert result["arrays"]["classification"].item() == 0
    assert result["arrays"]["descriptive_classification"].item() == 1
    assert result["summary"]["descriptive_reinforced"] == 1
    assert result["summary"]["reinforced"] == 0
    assert result["arrays"]["lower"].item() <= .1


@pytest.mark.parametrize("alpha,limited", [(.001, True), (.05, False)])
def test_bootstrap_tail_resolution_is_reported(alpha, limited):
    result = _summary(_state([[1], [2], [3]]), _state([[0], [0], [0]]),
                      infer=True, bootstrap_draws=200, alpha=alpha)
    assert result["summary"]["bootstrap"]["expected_tail_draws"] == pytest.approx(200 * alpha)
    assert result["summary"]["bootstrap"]["resolution_limited"] is limited


def test_constant_effect_inference_reports_degenerate_columns():
    result = _summary(_state([[3, 0], [3, 0]]), _state([[1, 0], [1, 0]]), infer=True, bootstrap_draws=50)
    np.testing.assert_array_equal(result["arrays"]["classification"], [1, 0])
    assert result["summary"]["bootstrap"]["zero_variance_features"] == 2
    assert result["summary"]["bootstrap"]["critical_value"] == 0
    json.dumps(result["summary"], allow_nan=False)


@pytest.mark.parametrize("kwargs", [
    {"min_support": 1.5}, {"min_support": 0}, {"effect_floor": -1}, {"effect_floor": float("nan")},
    {"alpha": 0}, {"alpha": 1}, {"seed": -1}, {"feature_chunk": 0}, {"infer": 1},
    {"bootstrap_draws": 0}, {"bootstrap_draws": 1, "infer": True},
])
def test_summary_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        _summary(_state([[1], [1]]), _state([[0], [0]]), **kwargs)


def test_inference_rejects_one_family_but_descriptive_supports_it():
    kwargs = {"effect_floor": .1, "min_support": 1}
    args = (_state([[1], [2]]), _state([[0], [0]]), _questions(["a", "a"]), [1])
    assert summarize_pair(*args, **kwargs)["summary"]["families"] == 1
    with pytest.raises(ValueError, match="two independent families"):
        summarize_pair(*args, infer=True, **kwargs)


def test_decoder_weighted_overflow_is_rejected():
    with pytest.raises(ValueError, match="overflow"):
        summarize_pair(_state([[1e300]]), _state([[0]]), _questions(["a"]), [1e300],
                       effect_floor=.1, min_support=1)


@pytest.mark.parametrize("case", ["duplicate", "missing_family", "norm_shape", "nan", "negative", "firing", "mismatch"])
def test_summary_rejects_misaligned_or_invalid_inputs(case):
    new, old, questions, norms = _state([[1], [2]]), _state([[0], [0]]), _questions(["a", "b"]), [1]
    if case == "duplicate":
        questions[1]["sample_id"] = questions[0]["sample_id"]
    elif case == "missing_family":
        del questions[0]["family_id"]
    elif case == "norm_shape":
        norms = [1, 2]
    elif case == "nan":
        new["mean_activation"][0, 0] = np.nan
    elif case == "negative":
        new["mean_activation"][0, 0] = -1
    elif case == "firing":
        new["firing_rate"][0, 0] = 2
    elif case == "mismatch":
        old = _state([[0]])
    with pytest.raises(ValueError):
        summarize_pair(new, old, questions, norms, effect_floor=.1, min_support=1)


def _trajectory(steps=(0, 1, 4, 16), means=None, firing=None, **kwargs):
    states = [{"kind": "base" if step == 0 else "rl", "arm": "base" if step == 0 else "frontier", "seed": 42,
               "trainer_step": step} for step in steps]
    options = {"off_threshold": .01, "on_threshold": .1, "effect_floor": .2,
               "min_late_points": 2, "max_step_gap": 12}
    options.update(kwargs)
    return classify_trajectory(states, means, firing, **options)


def test_irregular_checkpoint_trajectory_has_observation_brackets_and_persistence():
    result = _trajectory(means=[[0, 3, 3], [0, 3, 3], [1, 2, 4], [1.2, 1, 5]],
                         firing=[[0, .8, .8], [0, .8, .8], [.2, .6, .8], [.3, .4, .8]])
    arrays = result["arrays"]
    np.testing.assert_array_equal(arrays["recruitment"], [True, False, False])
    np.testing.assert_array_equal(arrays["suppression"], [False, True, False])
    np.testing.assert_array_equal(arrays["reinforcement"], [False, False, True])
    np.testing.assert_array_equal(arrays["extinction"], [False, False, False])
    assert arrays["first_recruitment_left_step"].tolist() == [1, -1, -1]
    assert arrays["first_recruitment_right_step"].tolist() == [4, -1, -1]
    assert arrays["persistent_recruitment"].tolist() == [True, False, False]
    assert arrays["persistent_suppression"].tolist() == [False, True, False]
    assert result["summary"]["steps"] == [0, 1, 4, 16]
    json.dumps(result["summary"], allow_nan=False)


def test_final_only_or_transient_recruitment_is_not_persistent():
    result = _trajectory(means=[[0, 0], [1, 0], [0, 0], [0, 1]],
                         firing=[[0, 0], [.2, 0], [0, 0], [0, .2]])
    assert result["arrays"]["recruitment"].tolist() == [True, True]
    assert result["arrays"]["persistent_recruitment"].tolist() == [False, False]
    assert result["arrays"]["final_recruitment"].tolist() == [False, True]
    assert result["arrays"]["transient_recruitment"].tolist() == [True, False]


def test_direction_reversal_requires_opposite_effects_beyond_floor():
    result = _trajectory(means=[[1, 1], [2, 2], [.5, .9], [1, 1]],
                         firing=[[.5, .5], [.5, .5], [.5, .5], [.5, .5]])
    assert result["arrays"]["direction_reversal"].tolist() == [True, False]
    assert result["summary"]["direction_reversal"] == 1


@pytest.mark.parametrize("gap, reason", [(11, "late_checkpoint_gap_exceeds_limit"), (None, "max_step_gap_not_set")])
def test_missing_or_large_gap_policy_disables_persistence(gap, reason):
    result = _trajectory(means=[[0], [0], [1], [1]], firing=[[0], [0], [.2], [.2]], max_step_gap=gap)
    assert result["arrays"]["recruitment"].tolist() == [True]
    assert result["arrays"]["persistent_recruitment"].tolist() == [False]
    assert result["summary"]["persistence_disabled_reason"] == reason


def test_insufficient_checkpoints_does_not_claim_persistence():
    result = _trajectory(steps=(0, 116), means=[[0], [1]], firing=[[0], [.2]], max_step_gap=116)
    assert result["arrays"]["first_recruitment_left_step"].tolist() == [0]
    assert result["arrays"]["first_recruitment_right_step"].tolist() == [116]
    assert result["summary"]["persistence_disabled_reason"] == "insufficient_post_base_points"


def test_recruitment_requires_baseline_inactivity_firing_and_amplitude():
    result = _trajectory(steps=(0, 1, 2), means=[[0, 1, 0, 0], [1, 2, 1, .1], [1, 2, 1, .1]],
                         firing=[[.01, .2, 0, 0], [.1, .3, .05, .1], [.1, .3, .05, .1]])
    assert result["arrays"]["recruitment"].tolist() == [True, False, False, False]
    assert result["arrays"]["reinforcement"].tolist() == [False, True, False, False]


def test_suppression_and_extinction_are_distinct():
    result = _trajectory(steps=(0, 1, 2), means=[[3, 3], [2, 1], [2, 1]],
                         firing=[[.8, .8], [.5, 0], [.5, 0]])
    assert result["arrays"]["persistent_suppression"].tolist() == [True, True]
    assert result["arrays"]["persistent_extinction"].tolist() == [False, True]


@pytest.mark.parametrize("case", ["no_base", "repeat_base", "repeat_step", "reverse_steps", "mixed_arm", "mixed_seed"])
def test_trajectory_rejects_ambiguous_state_sequences(case):
    states = [{"kind": "base", "arm": "base", "seed": 42, "trainer_step": 0},
              {"kind": "rl", "arm": "frontier", "seed": 42, "trainer_step": 1},
              {"kind": "rl", "arm": "frontier", "seed": 42, "trainer_step": 2}]
    if case == "no_base":
        states[0]["kind"] = "rl"
    elif case == "repeat_base":
        states[1]["kind"] = "base"
    elif case == "repeat_step":
        states[2]["trainer_step"] = 1
    elif case == "reverse_steps":
        states[1]["trainer_step"] = 3
    elif case == "mixed_arm":
        states[2]["arm"] = "hard"
    elif case == "mixed_seed":
        states[2]["seed"] = 43
    with pytest.raises(ValueError):
        classify_trajectory(states, [[0], [1], [1]], [[0], [.2], [.2]],
                            off_threshold=.01, on_threshold=.1, effect_floor=.2)


@pytest.mark.parametrize("kwargs", [{"off_threshold": .1, "on_threshold": .1}, {"on_threshold": 2},
                                    {"min_late_points": 1}, {"max_step_gap": 0}])
def test_trajectory_rejects_invalid_thresholds(kwargs):
    with pytest.raises(ValueError):
        _trajectory(means=[[0], [0], [1], [1]], firing=[[0], [0], [.2], [.2]], **kwargs)
