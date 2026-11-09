"""Select controls from a frozen discovery cache, never intervention outcomes."""
from __future__ import annotations

import math

import numpy as np


def select_controls(dictionary, cache, targets, *, count=3, seed=42, norm_ratio=1.25, firing_ratio=1.5,
                    split="discovery", segment="response"):
    import torch

    if split not in ("discovery", "validation") or type(count) is not int or count < 1:
        raise ValueError("controls require discovery/validation and a positive count")
    if type(seed) is not int or seed < 0 or not all(math.isfinite(v) and v >= 1 for v in (norm_ratio, firing_ratio)):
        raise ValueError("invalid control matching seed or ratio")
    if cache.manifest["bank_id"] != dictionary.metadata["bank_id"] or cache.manifest["hook"] != dictionary.metadata["hook"]:
        raise ValueError("control cache and dictionary differ")
    width = dictionary.W_dec.shape[0]
    if not targets or len(set(targets)) != len(targets) or any(type(i) is not int or not 0 <= i < width for i in targets):
        raise ValueError("invalid target features")
    # Equal question weighting, irrespective of response length/count.
    question_firing = {}
    device = dictionary.W_dec.device
    with torch.inference_mode():
        for row in cache.index:
            if row["split"] != split:
                continue
            mask = np.array([s == segment for s in row["activation_segments"]])
            if not mask.any():
                continue
            h = torch.tensor(np.asarray(cache.read(row))[mask], device=device)
            firing = (dictionary.encode(h) > 0).float().mean(0).cpu().numpy()
            question_firing.setdefault(row["sample_id"], []).append(firing)
    if not question_firing:
        raise ValueError("no control-matching observations in the selected split/segment")
    firing = np.mean([np.mean(v, axis=0) for v in question_firing.values()], axis=0)
    norm = (dictionary.W_dec * dictionary.scale).norm(dim=1).cpu().numpy()
    if not np.isfinite(firing).all() or not np.isfinite(norm).all():
        raise ValueError("non-finite control statistics")
    used = set(targets)
    rng = np.random.default_rng(seed)
    groups, matches = [], []
    for group in range(count):
        selected = []
        for target in targets:
            if firing[target] <= 0 or norm[target] <= 0:
                raise ValueError("target has no activity or decoder direction; cannot match controls")
            eligible = [i for i in range(width) if i not in used and norm[i] > 0 and firing[i] > 0
                        and max(norm[i] / norm[target], norm[target] / norm[i]) <= norm_ratio
                        and max(firing[i] / firing[target], firing[target] / firing[i]) <= firing_ratio]
            if not eligible:
                raise ValueError(f"no unused frequency/norm-matched control for feature {target}; do not silently relax tolerances")
            ordered = sorted(eligible, key=lambda i: (abs(math.log(norm[i] / norm[target]))
                                                      + abs(math.log(firing[i] / firing[target])), i))
            control = ordered[0] if group == 0 else int(rng.choice(ordered))
            used.add(control)
            selected.append(control)
            matches.append({"set": f"control-{group + 1}", "target": target, "control": control,
                            "target_norm": float(norm[target]), "control_norm": float(norm[control]),
                            "target_firing": float(firing[target]), "control_firing": float(firing[control])})
        groups.append({"id": f"control-{group + 1}", "role": "control", "features": selected})
    return {"dictionary_id": dictionary.metadata["dictionary_id"], "bank_id": cache.manifest["bank_id"],
            "cache_id": cache.manifest["cache_id"], "split": split, "segment": segment,
            "seed": seed, "norm_ratio": norm_ratio, "firing_ratio": firing_ratio,
            "questions": len(question_firing), "matches": matches,
            "feature_sets": [{"id": "target", "role": "target", "features": list(targets)}, *groups],
            "selection": "closest eligible control first; random eligible controls thereafter; no outcome selection"}
