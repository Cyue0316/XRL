"""Descriptive similarity of aligned, frozen-dictionary feature changes."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np

from xrl_analysis.sae.data import digest, within


def _overlap(left, right):
    intersection = int((left & right).sum())
    union = int((left | right).sum())
    return {"left_count": int(left.sum()), "right_count": int(right.sum()),
            "intersection": intersection, "union": union,
            "jaccard": intersection / union if union else None}


def compare_changes(left, right, *, top_ks):
    """Compare summarize_pair arrays; never interpret non-significance as absence.

    Cosine uses all signed decoder-weighted mean changes. Sets and top-k use
    descriptive effect/support candidates consistently at every checkpoint.
    Boundary ties are included, so actual top-k set sizes may exceed k. Empty
    unions, zero-norm cosine and sign agreement without shared candidates are
    undefined, not perfect agreement. These are descriptive metrics, not tests.
    """
    if (not isinstance(top_ks, list) or not top_ks or
            any(type(k) is not int or k < 1 for k in top_ks) or len(set(top_ks)) != len(top_ks)):
        raise ValueError("top_ks must be unique positive integers")
    vectors, classes = [], []
    for item in (left, right):
        vector = np.asarray(item["mean_delta"], dtype=np.float64)
        labels = np.asarray(item["descriptive_classification"])
        if (vector.ndim != 1 or not len(vector) or labels.shape != vector.shape or
                not np.isfinite(vector).all() or not np.isin(labels, [-1, 0, 1]).all()):
            raise ValueError("invalid feature change arrays")
        if np.any((labels != 0) & (np.sign(vector) != labels)):
            raise ValueError("feature classification disagrees with change direction")
        vectors.append(vector)
        classes.append(labels)
    a, b = vectors
    ca, cb = classes
    if a.shape != b.shape:
        raise ValueError("feature vectors must use the same dictionary width")
    # Scale first to avoid overflow in norms/dot products.
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    norms = [float(np.linalg.norm(v / scale)) if scale else 0. for v in vectors]
    resolved = [scale * n > np.finfo(float).eps * 32 for n in norms]
    cosine = float(np.clip(np.dot(a / scale / norms[0], b / scale / norms[1]), -1, 1)) if all(resolved) else None
    shared = (ca != 0) & (cb != 0)
    shared_count = int(shared.sum())
    result = {"features": len(a), "cosine": cosine,
              "left_l2": scale * norms[0], "right_l2": scale * norms[1],
              "l2_ratio_left_to_right": norms[0] / norms[1] if resolved[1] else None,
              "shared_changed": shared_count,
              "sign_agreement": float((ca[shared] == cb[shared]).mean()) if shared_count else None,
              "opposite_direction_count": int((ca[shared] != cb[shared]).sum()),
              "classification_kind": "descriptive_candidate", "top_k": []}
    for name, value in (("reinforced", 1), ("suppressed", -1), ("changed", None)):
        result[name] = _overlap(ca != 0 if value is None else ca == value,
                                cb != 0 if value is None else cb == value)
    for k in sorted(top_ks):
        masks = []
        for vector, labels in zip(vectors, classes):
            eligible = labels != 0
            magnitudes = np.abs(vector[eligible])
            cutoff = np.sort(magnitudes)[-min(k, len(magnitudes))] if len(magnitudes) else np.inf
            masks.append(eligible & (np.abs(vector) >= cutoff))
        overlap = _overlap(*masks)
        minimum = min(overlap["left_count"], overlap["right_count"])
        expected = overlap["left_count"] * overlap["right_count"] / len(a)
        denominator = minimum - expected
        result["top_k"].append({"k": k, **overlap,
                                "overlap_fraction": overlap["intersection"] / minimum if minimum else None,
                                "expected_random_intersection": expected,
                                "adjusted_overlap": (overlap["intersection"] - expected) / denominator if denominator > 0 else None})
    if not np.isfinite([result["left_l2"], result["right_l2"]]).all():
        raise ValueError("feature change magnitude overflow")
    return result


def summarize_similarities(comparisons, root, config):
    """Load one pair of O(F) summaries at a time, pairing exact real steps only."""
    groups = defaultdict(dict)
    for comparison in comparisons:
        if config["arms"] and comparison["arm"] not in config["arms"]:
            continue
        key = comparison["kind"], comparison["arm"], comparison["reference_arm"], comparison["seed"]
        if comparison["step"] in groups[key]:
            raise ValueError("ambiguous duplicate similarity trajectory")
        groups[key][comparison["step"]] = comparison
    rows, gaps = [], []
    for left_key, right_key in combinations(sorted(groups), 2):
        basis, arm_a, ref_a, seed_a = left_key
        other_basis, arm_b, ref_b, seed_b = right_key
        if basis != other_basis:
            continue
        if seed_a == seed_b and arm_a != arm_b:
            kind = "cross_arm"
        elif config["cross_seed"] and seed_a != seed_b and (arm_a, ref_a) == (arm_b, ref_b):
            kind = "cross_seed"
        else:
            continue
        left, right = groups[left_key], groups[right_key]
        common = sorted(left.keys() & right.keys())
        identity = {"basis": basis, "kind": kind, "left_arm": arm_a, "right_arm": arm_b,
                    "left_reference": ref_a, "right_reference": ref_b, "left_seed": seed_a, "right_seed": seed_b}
        gaps.append({**identity, "common_steps": common, "left_only_steps": sorted(left.keys() - right.keys()),
                     "right_only_steps": sorted(right.keys() - left.keys())})
        for step in common:
            records = [left[step], right[step]]
            paths = [within(root, record["features_file"]) for record in records]
            if any(digest(path) != record["sha256"] for path, record in zip(paths, records)):
                raise ValueError("comparison arrays changed before similarity analysis")
            # COSEC: bounded manifest paths and numeric-only NPZ loading preserve
            # the existing analysis artifact trust boundary.
            with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
                cells_a = {cell["stratum"]: cell for cell in records[0]["cells"]}
                cells_b = {cell["stratum"]: cell for cell in records[1]["cells"]}
                if cells_a.keys() != cells_b.keys():
                    raise ValueError("similarity observation strata differ")
                for stratum, cell_a in cells_a.items():
                    cell_b = cells_b[stratum]
                    arrays = [{key: source[cell["array_prefix"] + key]
                               for key in ("mean_delta", "descriptive_classification")}
                              for source, cell in ((a, cell_a), (b, cell_b))]
                    metrics = compare_changes(*arrays, top_ks=config["top_ks"])
                    rows.append({**identity, "step": step, "stratum": stratum,
                                 "left_comparison": records[0]["id"], "right_comparison": records[1]["id"], **metrics})
    return rows, gaps
