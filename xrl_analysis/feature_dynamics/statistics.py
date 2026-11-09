"""Question-paired feature changes and observational checkpoint trajectories.

The bootstrap samples prompt families, retaining every sampled family's questions
and their original equal-question weights. Confidence intervals describe the
fixed training run's observation-bank uncertainty, never training-seed variance.
This module performs no file, model, or GPU operations.
"""
from __future__ import annotations

import math

import numpy as np


def _real(value, name, *, minimum=0, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < minimum or (strict and value == minimum):
        raise ValueError(f"{name} must be {'greater than' if strict else 'at least'} {minimum}")
    return float(value)


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _matrix(value, name, shape=None):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or min(array.shape) < 1 or (shape is not None and array.shape != shape):
        raise ValueError(f"{name} must be a nonempty matrix with the expected shape")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values")
    return array


def _state_arrays(value, name, shape=None):
    if not isinstance(value, dict) or not {"mean_activation", "firing_rate"} <= value.keys():
        raise ValueError(f"{name} requires mean_activation and firing_rate matrices")
    means = _matrix(value["mean_activation"], f"{name}.mean_activation", shape)
    firing = _matrix(value["firing_rate"], f"{name}.firing_rate", means.shape)
    if np.any(means < 0) or np.any((firing < 0) | (firing > 1)):
        raise ValueError("SAE activation means must be nonnegative and firing rates in [0, 1]")
    return means, firing


def _families(questions, count):
    if not isinstance(questions, list) or len(questions) != count:
        raise ValueError("questions must align exactly with matrix rows")
    samples, families = set(), {}
    indices = []
    for row in questions:
        if not isinstance(row, dict):
            raise ValueError("question metadata must contain objects")
        for name in ("sample_id", "family_id", "difficulty_initial"):
            if not isinstance(row.get(name), str) or not row[name]:
                raise ValueError(f"question requires nonempty {name}")
        if row["sample_id"] in samples:
            raise ValueError("duplicate sample_id in questions")
        samples.add(row["sample_id"])
        family = row["family_id"]
        families.setdefault(family, len(families))
        indices.append(families[family])
    return np.asarray(indices, dtype=np.int64), len(families)


def _bootstrap_means(values, family_index, family_count, draws, seed):
    """Replay identical draws per feature chunk; never allocate draws x all F."""
    sums = np.zeros((family_count, values.shape[1]), dtype=np.float64)
    np.add.at(sums, family_index, values)
    sizes = np.bincount(family_index, minlength=family_count)
    result = np.empty((draws, values.shape[1]), dtype=np.float64)
    rng = np.random.default_rng(seed)
    batch_size = max(1, min(128, 1_000_000 // family_count))
    probabilities = np.full(family_count, 1 / family_count)
    for start in range(0, draws, batch_size):
        count = min(batch_size, draws - start)
        weights = rng.multinomial(family_count, probabilities, size=count)
        result[start:start + count] = (weights @ sums) / (weights @ sizes)[:, None]
    return result


def summarize_pair(new, old, questions, decoder_norm, *, effect_floor, min_support,
                   top_k=20, infer=False, bootstrap_draws=1000, alpha=.05, seed=42,
                   feature_chunk=256):
    """Summarize ``new - old`` on exactly aligned equal-weight question rows.

    ``effect_floor`` has residual-stream units: per-question SAE activation
    differences are multiplied by their original-space decoder column norm.
    ``min_support`` is an integer question count; support counts absolute paired
    differences strictly greater than the floor. Classification is int8 -1/0/+1
    (suppressed/unresolved/reinforced). Descriptive classification uses mean and
    support alone. Inferential classification additionally requires a simultaneous
    max-t family-cluster bootstrap interval beyond the effect floor. The maximum
    covers *all* columns supplied, with caller-managed alpha for additional jobs.

    ``lower``/``upper`` are NaN when inference is disabled. JSON-safe ``summary``
    has explicit interpretation and None for concentration at exactly zero mass.
    """
    floor = _real(effect_floor, "effect_floor")
    _positive_int(min_support, "min_support")
    _positive_int(top_k, "top_k")
    _positive_int(feature_chunk, "feature_chunk")
    if type(infer) is not bool:
        raise ValueError("infer must be boolean")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    _positive_int(bootstrap_draws, "bootstrap_draws")
    alpha = _real(alpha, "alpha", strict=True)
    if alpha >= 1:
        raise ValueError("alpha must lie in (0, 1)")
    new_means, new_firing = _state_arrays(new, "new")
    old_means, old_firing = _state_arrays(old, "old", new_means.shape)
    count, features = new_means.shape
    family_index, family_count = _families(questions, count)
    norms = np.asarray(decoder_norm, dtype=np.float64)
    if norms.shape != (features,) or not np.isfinite(norms).all() or np.any(norms < 0):
        raise ValueError("decoder_norm must contain one finite nonnegative value per feature")
    if infer and (family_count < 2 or bootstrap_draws < 2):
        raise ValueError("inference requires at least two independent families and two bootstrap draws")
    arrays = {key: np.empty(features, dtype=np.float64) for key in
              ("mean_delta", "raw_mean_delta", "mean_abs_delta", "delta_firing", "support_fraction",
               "base_mean_activation", "new_mean_activation", "base_firing_rate", "new_firing_rate")}
    arrays["support"] = np.empty(features, dtype=np.int64)
    arrays["lower"] = np.full(features, np.nan)
    arrays["upper"] = np.full(features, np.nan)
    standard_errors = np.zeros(features)
    max_statistics = np.zeros(bootstrap_draws) if infer else None
    for start in range(0, features, feature_chunk):
        stop = min(features, start + feature_chunk)
        selection = slice(start, stop)
        raw_delta = new_means[:, selection] - old_means[:, selection]
        with np.errstate(over="raise", invalid="raise"):
            try:
                delta = raw_delta * norms[selection]
            except FloatingPointError as error:
                raise ValueError("decoder-weighted activation changes overflow") from error
        mean = delta.mean(axis=0)
        arrays["mean_delta"][selection] = mean
        arrays["raw_mean_delta"][selection] = raw_delta.mean(axis=0)
        arrays["mean_abs_delta"][selection] = np.abs(delta).mean(axis=0)
        arrays["delta_firing"][selection] = (new_firing[:, selection] - old_firing[:, selection]).mean(axis=0)
        support = (np.abs(delta) > floor).sum(axis=0)
        arrays["support"][selection] = support
        arrays["support_fraction"][selection] = support / count
        arrays["base_mean_activation"][selection] = old_means[:, selection].mean(axis=0)
        arrays["new_mean_activation"][selection] = new_means[:, selection].mean(axis=0)
        arrays["base_firing_rate"][selection] = old_firing[:, selection].mean(axis=0)
        arrays["new_firing_rate"][selection] = new_firing[:, selection].mean(axis=0)
        if infer:
            replicates = _bootstrap_means(delta, family_index, family_count, bootstrap_draws, seed)
            deviations = replicates - mean
            stderr = replicates.std(axis=0, ddof=1)
            # Exact/near-constant columns have no empirically estimable variation.
            scale_floor = np.finfo(np.float64).eps * np.maximum(np.max(np.abs(delta), axis=0), 1) * 16
            varying = stderr > scale_floor
            stderr[~varying] = 0
            standard_errors[selection] = stderr
            if varying.any():
                chunk_max = np.max(np.abs(deviations[:, varying]) / stderr[varying], axis=1)
                max_statistics = np.maximum(max_statistics, chunk_max)
    critical = None
    if infer:
        # The same feature-wise denominator is used across replicates (max-t).
        critical = float(np.quantile(max_statistics, 1 - alpha, method="higher"))
        arrays["lower"] = arrays["mean_delta"] - critical * standard_errors
        arrays["upper"] = arrays["mean_delta"] + critical * standard_errors
    eligible = arrays["support"] >= min_support
    descriptive = np.zeros(features, dtype=np.int8)
    descriptive[eligible & (arrays["mean_delta"] > floor)] = 1
    descriptive[eligible & (arrays["mean_delta"] < -floor)] = -1
    arrays["descriptive_classification"] = descriptive
    positive = arrays["lower"] if infer else arrays["mean_delta"]
    negative = arrays["upper"] if infer else arrays["mean_delta"]
    classification = np.zeros(features, dtype=np.int8)
    classification[eligible & (positive > floor)] = 1
    classification[eligible & (negative < -floor)] = -1
    arrays["classification"] = classification
    arrays["bootstrap_standard_error"] = standard_errors if infer else np.full(features, np.nan)
    mass = arrays["mean_abs_delta"]
    total_mass = float(mass.sum())
    mean_mass = float(np.abs(arrays["mean_delta"]).sum())
    if not all(np.isfinite(arrays[key]).all() for key in ("mean_delta", "mean_abs_delta")) or not all(
            math.isfinite(value) for value in (total_mass, mean_mass)):
        raise ValueError("activation change statistics overflow")
    # The zero boundary is numerical only; scientific detection uses effect_floor.
    mass_resolution = np.finfo(np.float64).eps * max(1, features)
    has_mass = total_mass > mass_resolution
    shares = mass / total_mass if has_mass else None
    summary = {
        "questions": count, "families": family_count, "features": features,
        "reinforced": int((classification == 1).sum()), "suppressed": int((classification == -1).sum()),
        "unresolved": int((classification == 0).sum()), "effect_floor": floor, "min_support": min_support,
        "descriptive_reinforced": int((descriptive == 1).sum()),
        "descriptive_suppressed": int((descriptive == -1).sum()),
        "descriptive_unresolved": int((descriptive == 0).sum()),
        "infer": infer, "classification_kind": "simultaneous_interval" if infer else "descriptive_candidate",
        "top_k": min(top_k, features), "total_absolute_change": total_mass,
        "absolute_mean_change": mean_mass,
        "cancellation_fraction": float(np.clip(1 - mean_mass / total_mass, 0, 1)) if has_mass else None,
        "top_k_mass": float(np.sort(shares)[-top_k:].sum()) if has_mass else None,
        "effective_features": float(1 / np.square(shares).sum()) if has_mass else None,
        "zero_mass_resolution": mass_resolution, "change_units": "activation_times_original_decoder_norm",
        "concentration_basis": "mean_absolute_question_delta",
        "bootstrap": {"method": "family_cluster_ratio_max_t", "draws": bootstrap_draws,
                      "seed": seed, "alpha": alpha, "critical_value": critical,
                      "expected_tail_draws": float(bootstrap_draws * alpha),
                      "resolution_limited": bootstrap_draws * alpha < 10,
                      "zero_variance_features": int((standard_errors == 0).sum()),
                      "simultaneous_features": features} if infer else None,
        "interpretation": ("Family-cluster simultaneous intervals measure observation-bank uncertainty for a fixed "
                           "training run; they do not measure training-seed variability. Constant columns can have "
                           "degenerate empirical intervals. When resolution_limited is true, the allocated tail "
                           "contains fewer than ten expected bootstrap draws and the interval quantile is poorly resolved." if infer else
                           "Descriptive candidates only; no statistical significance or training-seed stability claim."),
    }
    return {"arrays": arrays, "summary": summary}


def classify_trajectory(states, means, firing, *, off_threshold, on_threshold, effect_floor,
                        min_late_points=2, max_step_gap=None):
    """Classify observed trajectories without interpolating missing checkpoints.

    States must begin with a unique base (kind='base', step 0), followed by a
    single arm/seed's strictly increasing positive trainer steps. ``means`` must
    already use decoder-norm-weighted units. Off/on thresholds apply to firing
    probabilities and have a strict gap. Recruitment starts from a base feature
    at/below off_threshold and later exceeds on_threshold and effect_floor;
    reinforcement/suppression require base firing at/above on_threshold and
    positive/negative mean changes. Extinction is suppression at/below off.

    Event intervals are the previous observed step and first qualifying step,
    not an inferred exact onset. Persistence means the final min_late_points
    *observed* states all qualify and adjacent gaps obey max_step_gap. A missing
    gap policy disables persistent labels. No label asserts between-checkpoint
    continuity, cross-seed reproducibility, or causality.
    """
    off = _real(off_threshold, "off_threshold")
    on = _real(on_threshold, "on_threshold")
    floor = _real(effect_floor, "effect_floor")
    if not 0 <= off < on <= 1:
        raise ValueError("firing thresholds must satisfy 0 <= off_threshold < on_threshold <= 1")
    _positive_int(min_late_points, "min_late_points")
    if min_late_points < 2:
        raise ValueError("persistence requires at least two observed post-base points")
    if max_step_gap is not None:
        _positive_int(max_step_gap, "max_step_gap")
    values = _matrix(means, "means")
    rates = _matrix(firing, "firing", values.shape)
    if np.any(values < 0) or np.any((rates < 0) | (rates > 1)):
        raise ValueError("means must be nonnegative and firing rates in [0, 1]")
    if not isinstance(states, list) or len(states) != len(values) or not all(isinstance(s, dict) for s in states):
        raise ValueError("states must align with trajectory rows")
    steps = []
    for state in states:
        step = state.get("trainer_step")
        if type(step) is not int or step < 0:
            raise ValueError("trainer_step must be a nonnegative integer")
        steps.append(step)
    if states[0].get("kind") != "base" or steps[0] != 0:
        raise ValueError("trajectory must begin with the base state at step 0")
    if any(s.get("kind") == "base" for s in states[1:]) or any(a >= b for a, b in zip(steps, steps[1:])):
        raise ValueError("only one base state and strictly increasing positive checkpoint steps are allowed")
    for key in ("arm", "seed"):
        identities = {state.get(key) for state in states[1:]}
        if len(identities) > 1:
            raise ValueError(f"trajectory mixes {key} values")
    delta = values - values[0]
    base_off = rates[0] <= off
    base_on = rates[0] >= on
    masks = {
        "recruitment": base_off & (rates >= on) & (delta > floor),
        "reinforcement": base_on & (delta > floor),
        "suppression": base_on & (delta < -floor),
    }
    masks["extinction"] = masks["suppression"] & (rates <= off)
    enough = len(states) - 1 >= min_late_points
    gap_allowed = (max_step_gap is not None and enough and
                   all(b - a <= max_step_gap for a, b in zip(steps[-min_late_points:], steps[-min_late_points + 1:])))
    arrays = {}
    features = values.shape[1]
    for event, mask in masks.items():
        mask[0] = False
        any_event = mask.any(axis=0)
        first = mask.argmax(axis=0)
        left = np.full(features, -1, dtype=np.int64)
        right = np.full(features, -1, dtype=np.int64)
        for feature in np.flatnonzero(any_event):
            right[feature] = steps[first[feature]]
            left[feature] = steps[first[feature] - 1]
        arrays[event] = any_event
        arrays[f"{event}_points"] = mask.sum(axis=0)
        arrays[f"first_{event}_left_step"] = left
        arrays[f"first_{event}_right_step"] = right
        arrays[f"persistent_{event}"] = (mask[-min_late_points:].all(axis=0) if gap_allowed else
                                          np.zeros(features, dtype=bool))
        arrays[f"final_{event}"] = mask[-1]
        arrays[f"transient_{event}"] = any_event & ~mask[-1]
    # A reversal requires above-floor mean changes on both sides of base;
    # no inference about unseen steps or population-level persistence is made.
    arrays["direction_reversal"] = (delta > floor).any(axis=0) & (delta < -floor).any(axis=0)
    summary = {
        "steps": steps, "features": features, "post_base_points": len(states) - 1,
        "off_threshold": off, "on_threshold": on, "effect_floor": floor,
        "min_late_points": min_late_points, "max_step_gap": max_step_gap,
        "persistence_assessable": bool(gap_allowed),
        "persistence_disabled_reason": (None if gap_allowed else "max_step_gap_not_set" if max_step_gap is None else
                                        "insufficient_post_base_points" if not enough else "late_checkpoint_gap_exceeds_limit"),
        "events": {event: {"ever": int(arrays[event].sum()),
                           "final": int(arrays[f"final_{event}"].sum()),
                           "transient": int(arrays[f"transient_{event}"].sum()),
                           "persistent": int(arrays[f"persistent_{event}"].sum())} for event in masks},
        "direction_reversal": int(arrays["direction_reversal"].sum()),
        "limitations": "Intervals bracket the first observed event only. Persistence describes the final observed "
                       "checkpoints under the explicit gap rule, not continuous evolution between observations, "
                       "replication across training seeds, or a causal mechanism.",
    }
    return {"arrays": arrays, "summary": summary}
