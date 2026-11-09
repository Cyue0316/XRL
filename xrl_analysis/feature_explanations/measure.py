"""One checkpoint's shared-corpus lens and residual-preserving validation."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from xrl_analysis.adapters import JacobianLensAdapter
from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.mechanisms.readout import lens_directions, output_link
from xrl_analysis.sae.model_io import intervene


class FrozenTokenLensModel:
    """Use the exact frozen fit tokens instead of decode/re-tokenize round trips."""

    def __init__(self, backend, rows):
        self.backend = backend
        self.rows = {r["response_id"]: r["input_ids"] for r in rows}

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def encode(self, text, *, max_length=128):
        return torch.tensor([self.rows[text][:max_length]], dtype=torch.long, device=self.backend.input_device)


def fit_lens(model, tokenizer, dictionary, features, fit_rows, options, output):
    adapter = JacobianLensAdapter()
    jlens = adapter.load_module()
    layer = int(dictionary.metadata["hook"].rsplit(".", 1)[-1])
    flags = [p.requires_grad for p in model.parameters()]
    try:
        wrapped = FrozenTokenLensModel(jlens.from_hf(model, tokenizer), fit_rows)
        lens = adapter.fit(wrapped, [r["response_id"] for r in fit_rows], source_layers=[layer],
                           dim_batch=options["dim_batch"], max_seq_len=options["max_seq_len"],
                           skip_first=options["skip_first"], checkpoint_every=None)
    finally:
        # HFLensModel freezes parameters; the exact output derivative needs a graph.
        for parameter, flag in zip(model.parameters(), flags):
            parameter.requires_grad_(flag)
    jacobian = lens.jacobians[layer].float()
    # COSEC: store a numeric-only Jacobian, never an executable/pickled object.
    with output.open("xb") as stream:
        np.save(stream, jacobian.cpu().numpy(), allow_pickle=False)
    result = lens_directions(model, dictionary, features, jacobian, tokenizer=tokenizer, top_k=options["top_k"])
    result.update(fit_response_ids=[r["response_id"] for r in fit_rows], fit_rows_hash=canonical_fingerprint(fit_rows),
                  fit_split="fit", token_protocol="exact bank tokens, explicit prefix truncation for lens fitting only")
    return result


def matched_controls(dictionary, firing, features, *, norm_ratio, firing_ratio):
    norms = (dictionary.W_dec * dictionary.scale).norm(dim=1).cpu().numpy()
    used, result = set(features), []
    for feature in features:
        candidates = []
        for other in range(len(norms)):
            if other in used or min(norms[feature], norms[other]) <= 0:
                continue
            nr = max(norms[feature], norms[other]) / min(norms[feature], norms[other])
            if firing[feature] == firing[other] == 0:
                fr = 1.
            elif min(firing[feature], firing[other]) <= 0:
                continue
            else:
                fr = max(firing[feature], firing[other]) / min(firing[feature], firing[other])
            if nr <= norm_ratio and fr <= firing_ratio:
                candidates.append((float(np.log(nr) + np.log(fr)), other))
        chosen = min(candidates)[1] if candidates else None
        if chosen is not None:
            used.add(chosen)
        result.append({"target": feature, "control": chosen, "target_norm": float(norms[feature]),
                       "target_firing": float(firing[feature]),
                       "control_norm": float(norms[chosen]) if chosen is not None else None,
                       "control_firing": float(firing[chosen]) if chosen is not None else None,
                       "missing_reason": None if chosen is not None else "no unused norm/firing matched feature"})
    return result


def segment_records(rows, split, segment):
    selected = []
    for row in rows:
        positions = [p for p, s in zip(row["activation_positions"], row["activation_segments"]) if s == segment]
        if row["split"] == split and positions:
            selected.append({**row, "activation_positions": positions, "activation_segments": [segment] * len(positions)})
    return selected


class SegmentDonor:
    def __init__(self, cache, segment):
        self.cache, self.segment = cache, segment
        self.manifest = cache.manifest
        self.original = {r["response_id"]: r for r in cache.index}
        self.index = [{**r, "activation_positions": [p for p, s in zip(r["activation_positions"], r["activation_segments"]) if s == segment]}
                      for r in cache.index]

    def read(self, row):
        original = self.original[row["response_id"]]
        return self.cache.read(original)[np.array(original["activation_segments"]) == self.segment]


def question_mean(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample_id"]].append(row[key])
    return float(np.mean([np.mean(v) for v in grouped.values()])) if grouped else None


def validate_features(model, dictionary, records, features, controls, options, donor, device, max_length):
    split = options["split"]
    link = output_link(model, dictionary, records, features, split=split, dose=options["dose"], max_length=max_length)
    for row in link["records"]:
        row["within_tolerance"] = row["absolute_error"] <= options["fd_atol"] + options["fd_rtol"] * abs(row["finite_difference"])
    results = []
    noop = intervene(model, dictionary, records, split=split, mode="noop", device=device, max_length=max_length)
    results.append({"role": "noop", "feature_id": None, "condition": "noop", **noop})
    for feature, role in [(f, "target") for f in features] + [(c["control"], "control") for c in controls if c["control"] is not None]:
        for scale in options["scales"]:
            result = intervene(model, dictionary, records, split=split, mode="feature-scale", features=[feature],
                               scale=scale, device=device, max_length=max_length)
            results.append({"role": role, "feature_id": feature, "condition": f"scale-{scale:g}", **result})
        if options["restore"] and role == "target" and donor is not None:
            result = intervene(model, dictionary, records, split=split, mode="restore", features=[feature],
                               donor=donor, device=device, max_length=max_length)
            results.append({"role": role, "feature_id": feature, "condition": "restore-base", **result})
    baseline_errors = [abs(r["delta_ce"]) for result in results for r in result["records"]
                       if result["condition"] in ("noop", "scale-1")]
    for result in results:
        result["question_mean_delta_ce"] = question_mean(result["records"], "delta_ce")
    return {"output_link": link, "interventions": results,
            "self_patch_valid": max(baseline_errors, default=0.) <= options["noop_atol"],
            "self_patch_max_abs_delta_ce": max(baseline_errors, default=0.),
            "scope": "fixed-text response CE and local derivatives; not free-generation correctness or training mediation"}
