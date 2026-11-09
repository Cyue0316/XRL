"""Known synthetic change patterns, missing grids and discovery selection."""
import json

import numpy as np
import pytest

from xrl_analysis.feature_dynamics.selection import select_trajectory_features
from xrl_analysis.feature_dynamics.similarity import compare_changes, summarize_similarities
from xrl_analysis.sae.data import digest


def changes(values, labels=None):
    values = np.asarray(values, dtype=float)
    return {"mean_delta": values, "descriptive_classification": np.sign(values) if labels is None else np.array(labels)}


def test_same_features_can_change_in_opposite_directions():
    left = changes([1, -2, 0, 3])
    same = compare_changes(left, changes([2, -4, 0, 6]), top_ks=[1, 2])
    reverse = compare_changes(left, changes([-1, 2, 0, -3]), top_ks=[1, 2])
    assert same["cosine"] == pytest.approx(1)
    assert same["l2_ratio_left_to_right"] == pytest.approx(.5)
    assert same["sign_agreement"] == 1
    assert reverse["cosine"] == pytest.approx(-1)
    assert reverse["changed"]["jaccard"] == 1
    assert reverse["reinforced"]["jaccard"] == 0
    assert reverse["sign_agreement"] == 0
    assert reverse["opposite_direction_count"] == 3


def test_topk_includes_ties_and_excludes_unsupported_changes():
    # The largest raw mean is unsupported; it must not dominate selected sets.
    result = compare_changes(changes([100, 2, 2, 0], [0, 1, 1, 0]),
                             changes([0, 2, 0, 2]), top_ks=[1, 50])
    for point in result["top_k"]:
        assert point["left_count"] == point["right_count"] == 2
        assert point["intersection"] == 1
        assert point["jaccard"] == pytest.approx(1 / 3)
        assert point["overlap_fraction"] == .5
        assert point["expected_random_intersection"] == 1
        assert point["adjusted_overlap"] == 0


def test_empty_sets_and_zero_vectors_are_undefined_not_perfect_matches():
    empty = compare_changes(changes([0, 0]), changes([0, 0]), top_ks=[1])
    for key in ("cosine", "sign_agreement", "l2_ratio_left_to_right"):
        assert empty[key] is None
    assert empty["changed"]["jaccard"] is None
    assert empty["top_k"][0]["jaccard"] is None
    one_empty = compare_changes(changes([1, 0]), changes([0, 0]), top_ks=[1])
    assert one_empty["changed"]["jaccard"] == 0
    assert one_empty["cosine"] is None
    json.dumps(empty, allow_nan=False)
    json.dumps(one_empty, allow_nan=False)


@pytest.mark.parametrize("values,labels,ks", [([np.nan], [1], [1]), ([1], [-1], [1]),
                                           ([1], [2], [1]), ([1], [1], [0]), ([1], [1], [1, 1])])
def test_invalid_similarity_inputs_fail(values, labels, ks):
    with pytest.raises(ValueError):
        compare_changes(changes(values, labels), changes([1]), top_ks=ks)


def test_similarity_pairs_only_exact_steps_and_separates_bases_seeds_and_strata(tmp_path):
    comparisons = []
    for basis in ("base", "matched"):
        for arm, seed, steps in (("easy", 42, [1, 3]), ("hard", 42, [1, 2]), ("easy", 43, [1, 4])):
            for step in steps:
                identity = f"{basis}-{arm}-{seed}-{step}"
                path = tmp_path / (identity + ".npz")
                a = changes([1, -1] if arm == "easy" else [-1, 1])
                np.savez(path, **{"all__" + k: v for k, v in a.items()},
                         **{"hard__" + k: v for k, v in changes([0, 0]).items()})
                comparisons.append({"id": identity, "kind": basis, "arm": arm, "seed": seed, "step": step,
                                    "reference_arm": "base" if basis == "base" else arm + "_matched",
                                    "features_file": path.name, "sha256": digest(path),
                                    "cells": [{"stratum": "all", "array_prefix": "all__"},
                                              {"stratum": "hard", "array_prefix": "hard__"}]})
    config = {"arms": [], "top_ks": [1], "cross_seed": True}
    rows, gaps = summarize_similarities(comparisons, tmp_path, config)
    assert len(rows) == 8  # 2 bases x (cross-arm + cross-seed) x 2 strata
    assert {r["step"] for r in rows} == {1}
    assert len(gaps) == 4
    assert all(g["common_steps"] == [1] for g in gaps)
    assert next(g for g in gaps if g["basis"] == "base" and g["kind"] == "cross_arm")["left_only_steps"] == [3]
    assert all(r["cosine"] is None for r in rows if r["stratum"] == "hard")
    assert all(r["cosine"] == pytest.approx(-1) for r in rows if r["stratum"] == "all" and r["kind"] == "cross_arm")
    assert all(r["cosine"] == pytest.approx(1) for r in rows if r["stratum"] == "all" and r["kind"] == "cross_seed")
    restricted, _ = summarize_similarities(comparisons, tmp_path, {**config, "arms": ["easy"]})
    assert {r["kind"] for r in restricted} == {"cross_seed"}
    (tmp_path / comparisons[0]["features_file"]).write_bytes(b"tamper")
    with pytest.raises(ValueError, match="arrays changed"):
        summarize_similarities(comparisons, tmp_path, config)
    comparisons[0]["features_file"] = "../escape.npz"
    with pytest.raises(ValueError, match="escapes"):
        summarize_similarities(comparisons, tmp_path, config)


def test_transient_selection_has_separate_quota_no_future_or_missing_endpoint_leakage():
    series = {"easy": {1: changes([0, 4, 0, 0]), 3: changes([2, 0, 0, 0]),
                       4: changes([0, 0, 999, 0])},
              "missing_endpoint": {1: changes([0, 0, 0, 999])}}
    result = select_trajectory_features(series, selection_step=3, top_k=1,
                                        transient_top_k=1, mode="endpoint_and_transient", effect_floor=.1)
    assert result["features"] == [0, 1]
    assert result["candidates"][1] == {"feature_id": 1, "reason": "transient", "contrast": "easy",
                                       "score": 4., "peak_step": 1, "endpoint_effect": 0.}
    assert result["missing_endpoint_contrasts"] == ["missing_endpoint"]
    endpoint = select_trajectory_features(series, selection_step=3, top_k=1,
                                          transient_top_k=1, mode="endpoint", effect_floor=.1)
    assert endpoint["features"] == [0]


def test_transient_is_not_just_endpoint_nonsignificance_and_needs_peak_support():
    series = {"arm": {1: changes([4, 3, 2], [0, 1, 1]), 3: changes([0, .2, 0], [0, 0, 0])}}
    result = select_trajectory_features(series, selection_step=3, top_k=3,
                                        transient_top_k=3, mode="endpoint_and_transient", effect_floor=.1)
    assert result["features"] == [2]
