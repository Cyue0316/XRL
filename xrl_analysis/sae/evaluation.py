"""Question-balanced reconstruction and aligned checkpoint-difference metrics."""

from __future__ import annotations

from collections import defaultdict
from itertools import groupby

import numpy as np
import torch

from xrl_analysis.sae.data import compatible


def _check(dictionary, cache, split):
    if split == "fit":
        raise ValueError("quality/feature evaluation must use a non-fit split")
    if (dictionary.metadata["bank_id"] != cache.manifest["bank_id"] or
            dictionary.metadata["hook"] != cache.manifest["hook"]):
        raise ValueError("dictionary and activation cache contracts differ")
    if not any(r["split"] == split for r in cache.index):
        raise ValueError(f"cache has no {split} responses")


def _aggregate(rows, measure):
    """Average positions, then responses, then questions for each difficulty/segment."""
    cells = {}
    for _, question_rows in groupby(sorted(rows, key=lambda r: (r["sample_id"], r["response_id"])), key=lambda r: r["sample_id"]):
        question = defaultdict(list)
        for row in question_rows:
            for segment, stats in measure(row):
                question[(row["difficulty_initial"], segment)].append(stats)
        for key, values in question.items():
            average = {name: np.mean([v[name] for v in values], axis=0) for name in values[0] if name != "ever_active"}
            active = np.logical_or.reduce([v["ever_active"] for v in values])
            if key not in cells:
                cells[key] = {"questions": 0, "responses": 0, "sums": {k: np.zeros_like(v) for k, v in average.items()},
                              "ever_active": np.zeros_like(active)}
            cell = cells[key]
            cell["questions"] += 1
            cell["responses"] += len(values)
            for name, value in average.items():
                cell["sums"][name] += value
            cell["ever_active"] |= active
    return cells


def evaluate(dictionary, cache, split="validation", device="cpu"):
    _check(dictionary, cache, split)

    @torch.inference_mode()
    def measure(row):
        h = torch.tensor(np.asarray(cache.read(row)), device=device)
        z = dictionary.encode(h)
        reconstruction = dictionary.decode(z)
        segments = np.asarray(row["activation_segments"])
        for segment in sorted(set(segments)):
            mask = torch.as_tensor(segments == segment, device=device)
            x, f, r = h[mask].double(), z[mask].double(), reconstruction[mask].double()
            yield str(segment), {"mse": float((x - r).square().sum(-1).mean()),
                                 "energy": float(x.square().sum(-1).mean()),
                                 "mean_h": x.mean(0).cpu().numpy(),
                                 "l0": float((f > 0).sum(-1).double().mean()),
                                 "features": f.mean(0).cpu().numpy(),
                                 "firing": (f > 0).double().mean(0).cpu().numpy(),
                                 "ever_active": (f > 0).any(0).cpu().numpy()}

    cells = _aggregate([r for r in cache.index if r["split"] == split], measure)
    summaries, means, firing = [], [], []
    for (difficulty, segment), cell in sorted(cells.items()):
        values = {k: v / cell["questions"] for k, v in cell["sums"].items()}
        variance = max(0., float(values["energy"] - np.square(values["mean_h"]).sum()))
        summaries.append({"difficulty_initial": difficulty, "segment": segment,
                          "questions": cell["questions"], "responses": cell["responses"],
                          "mse": float(values["mse"]), "l0": float(values["l0"]),
                          "nmse": float(values["mse"] / values["energy"]) if values["energy"] > 1e-12 else None,
                          "explained_variance": float(1 - values["mse"] / variance) if variance > 1e-12 else None,
                          "dead_latent_fraction": float((~cell["ever_active"]).mean())})
        means.append(values["features"])
        firing.append(values["firing"])
    return ({"dictionary_id": dictionary.metadata["dictionary_id"], "cache_id": cache.manifest["cache_id"],
             "state_id": cache.manifest["state_id"], "split": split,
             "aggregation": "positions/response, responses/question, then questions per cell",
             "ce_evaluated": False, "cells": summaries},
            {"mean_activation": np.stack(means), "firing_rate": np.stack(firing)})


def compare(dictionary, old, new, split="discovery", device="cpu", noise_floor=1e-6, top_k=20):
    compatible([old, new])
    _check(dictionary, old, split)
    _check(dictionary, new, split)
    if noise_floor < 0 or not np.isfinite(noise_floor) or top_k < 1:
        raise ValueError("invalid noise_floor or top_k")
    new_rows = {r["response_id"]: r for r in new.index}

    @torch.inference_mode()
    def measure(row):
        a = torch.tensor(np.asarray(old.read(row)), device=device)
        b = torch.tensor(np.asarray(new.read(new_rows[row["response_id"]])), device=device)
        za, zb = dictionary.encode(a), dictionary.encode(b)
        delta = b.double() - a.double()
        dz = zb - za
        decoded = (dz @ dictionary.W_dec * dictionary.scale).double()
        segments = np.asarray(row["activation_segments"])
        for segment in sorted(set(segments)):
            mask = torch.as_tensor(segments == segment, device=device)
            error = delta[mask] - decoded[mask]
            yield str(segment), {"mse": float(error.square().sum(-1).mean()),
                                 "energy": float(delta[mask].square().sum(-1).mean()),
                                 "features": dz[mask].double().mean(0).cpu().numpy(),
                                 "firing": ((zb[mask] > 0).double() - (za[mask] > 0).double()).mean(0).cpu().numpy(),
                                 "crossing": float(((zb[mask] > 0) != (za[mask] > 0)).double().mean()),
                                 "ever_active": ((za[mask] > 0) | (zb[mask] > 0)).any(0).cpu().numpy()}

    cells = _aggregate([r for r in old.index if r["split"] == split], measure)
    summaries, means, firing = [], [], []
    for (difficulty, segment), cell in sorted(cells.items()):
        v = {k: x / cell["questions"] for k, x in cell["sums"].items()}
        ids = np.argsort(-np.abs(v["features"]), kind="stable")[:top_k]
        resolved = bool(v["energy"] > noise_floor ** 2)
        summaries.append({"difficulty_initial": difficulty, "segment": segment, "questions": cell["questions"],
                          "delta_energy": float(v["energy"]), "delta_mse": float(v["mse"]),
                          "delta_rmse": float(np.sqrt(v["mse"])), "change_resolved": resolved,
                          "delta_nmse": float(v["mse"] / v["energy"]) if resolved else None,
                          "threshold_crossing_rate": float(v["crossing"]),
                          "top_features": [{"feature_id": int(i), "mean_delta_activation": float(v["features"][i]),
                                            "mean_delta_firing": float(v["firing"][i])} for i in ids]})
        means.append(v["features"])
        firing.append(v["firing"])
    return ({"dictionary_id": dictionary.metadata["dictionary_id"], "from_state": old.manifest["state_id"],
             "to_state": new.manifest["state_id"], "from_cache_id": old.manifest["cache_id"],
             "to_cache_id": new.manifest["cache_id"], "split": split, "noise_floor_l2": noise_floor,
             "noise_floor_note": "user-set threshold; calibrate with repeated inference before interpretation",
             "identity": "delta_h = scale * delta_z @ W_dec + delta_residual",
             "aggregation": "positions/response, responses/question, then questions per cell", "cells": summaries},
            {"mean_delta_activation": np.stack(means), "mean_delta_firing": np.stack(firing)})
