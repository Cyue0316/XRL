"""Discovery-only, reproducible selection of endpoint and transient candidates."""
from __future__ import annotations

import numpy as np


def select_trajectory_features(series, *, selection_step, top_k, mode, effect_floor, transient_top_k):
    """Rank supported effects, with a separate quota for peaks that return near base.

    Input series contain matched-effect summaries from the one selection seed,
    through selection_step only. Transients require the declared endpoint in
    the SAME contrast and an earlier supported effect whose endpoint magnitude
    is at/below effect_floor. No interpolation, confirmation or seed pooling.
    """
    if mode not in ("endpoint", "endpoint_and_transient"):
        raise ValueError("unknown trajectory selection_mode")
    if not series or any(type(k) is not int or k < 1 for k in (selection_step, top_k, transient_top_k)):
        raise ValueError("selection requires series and positive step/quotas")
    if not np.isfinite(effect_floor) or effect_floor < 0:
        raise ValueError("invalid selection effect floor")
    endpoint_scores, transient_scores, evidence = {}, {}, {}
    for contrast, points in sorted(series.items()):
        endpoint = points.get(selection_step)
        if endpoint is None:
            continue
        endpoint_values = np.asarray(endpoint["mean_delta"], dtype=float)
        if endpoint_values.ndim != 1 or not len(endpoint_values) or not np.isfinite(endpoint_values).all():
            raise ValueError("invalid selection endpoint array")
        for step, point in sorted(points.items()):
            if step > selection_step or step <= 0:
                continue
            values = np.asarray(point["mean_delta"], dtype=float)
            classes = np.asarray(point["descriptive_classification"])
            if (values.shape != endpoint_values.shape or classes.shape != values.shape or
                    not np.isfinite(values).all() or not np.isin(classes, [-1, 0, 1]).all() or
                    np.any((classes != 0) & (np.sign(values) != classes))):
                raise ValueError("selection feature arrays differ")
            for feature in np.flatnonzero((classes != 0) & (np.abs(values) > effect_floor)):
                feature = int(feature)
                score = float(abs(values[feature]))
                reason = "endpoint" if step == selection_step else "transient"
                if reason == "transient" and (mode == "endpoint" or abs(endpoint_values[feature]) > effect_floor):
                    continue
                scores = endpoint_scores if reason == "endpoint" else transient_scores
                if score > scores.get(feature, -1):
                    scores[feature] = score
                    evidence[reason, feature] = {"feature_id": feature, "reason": reason, "contrast": contrast,
                                                "score": score, "peak_step": step,
                                                "endpoint_effect": float(endpoint_values[feature])}
    selected, candidates = [], []
    for reason, scores, quota in (("endpoint", endpoint_scores, top_k), ("transient", transient_scores, transient_top_k)):
        for feature in sorted(scores, key=lambda f: (-scores[f], f))[:quota]:
            if feature not in selected:
                selected.append(feature)
            candidates.append(evidence[reason, feature])
    return {"features": selected, "candidates": candidates,
            "eligible_endpoint_features": len(endpoint_scores), "eligible_transient_features": len(transient_scores),
            "missing_endpoint_contrasts": sorted(c for c, points in series.items() if selection_step not in points)}
