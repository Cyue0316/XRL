"""Feature cards, auxiliary Jacobian-Lens readouts and local output derivatives."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch

from xrl_analysis.mechanisms.objective import token_statistics
from xrl_analysis.sae.model_io import hidden


def feature_cards(dictionary, cache, features, records, *, split="discovery", count=8, tokenizer=None):
    if split not in ("discovery", "validation") or count < 1:
        raise ValueError("feature discovery uses discovery/validation, not confirmation")
    if cache.manifest["bank_id"] != dictionary.metadata["bank_id"] or cache.manifest["hook"] != dictionary.metadata["hook"]:
        raise ValueError("feature-card cache contract mismatch")
    if not features or len(set(features)) != len(features) or any(type(f) is not int or not 0 <= f < len(dictionary.W_dec) for f in features):
        raise ValueError("invalid feature IDs")
    candidates = {f: [] for f in features}
    bank = {r["response_id"]: r for r in records}
    if {r["bank_id"] for r in records} != {dictionary.metadata["bank_id"]}:
        raise ValueError("feature-card bank mismatch")
    device = dictionary.W_dec.device
    with torch.no_grad():
        for row in cache.index:
            if row["split"] != split:
                continue
            source = bank[row["response_id"]]
            if source["token_hash"] != row["token_hash"]:
                raise ValueError("feature-card text mismatch")
            z = dictionary.encode(torch.tensor(np.asarray(cache.read(row)), device=device))
            for feature in features:
                for index, position in enumerate(row["activation_positions"]):
                    ids = source["input_ids"][max(0, position - 32):position + 1]
                    record = {"sample_id": row["sample_id"], "response_id": row["response_id"],
                              "difficulty_initial": row["difficulty_initial"], "position": position,
                              "segment": row["activation_segments"][index], "activation": float(z[index, feature]),
                              "context_token_ids": ids, "source_score": source.get("source_score")}
                    if tokenizer is not None:
                        record["context"] = tokenizer.decode(ids)
                    candidates[feature].append(record)
                # Bound memory while retaining top AND bottom examples.
                ordered = sorted(candidates[feature], key=lambda r: r["activation"])
                candidates[feature] = ordered if len(ordered) <= 2 * count else ordered[:count] + ordered[-count:]
    cards = []
    for feature, rows in candidates.items():
        ordered = sorted(rows, key=lambda r: r["activation"])
        if not ordered:
            raise ValueError("no feature-card examples")
        cards.append({"feature_id": feature, "decoder_norm_original_coordinates": float((dictionary.W_dec[feature] * dictionary.scale).norm()),
                      "high": list(reversed(ordered[-count:])), "low": ordered[:count]})
    return {"dictionary_id": dictionary.metadata["dictionary_id"], "cache_id": cache.manifest["cache_id"],
            "split": split, "cards": cards, "interpretation": "candidate contexts, not automatic functional labels"}


def lens_directions(model, dictionary, features, jacobian, *, tokenizer=None, top_k=20):
    """Same final-norm + unembedding convention as pinned jlens.HFLensModel.

    A direction is treated as a virtual residual for semantic ranking. This is
    not an exact derivative of logits at a real context (see output_link).
    """
    if jacobian.shape != (dictionary.W_dec.shape[1],) * 2 or not torch.isfinite(jacobian).all():
        raise ValueError("invalid layer Jacobian")
    if not features or any(type(f) is not int or not 0 <= f < len(dictionary.W_dec) for f in features):
        raise ValueError("invalid lens feature IDs")
    head = model.get_output_embeddings()
    norm = model.get_submodule("model.norm")
    device = head.weight.device
    if top_k < 1 or top_k > head.weight.shape[0]:
        raise ValueError("invalid vocabulary top_k")
    with torch.no_grad():
        directions = dictionary.W_dec[list(features)].float() * dictionary.scale
        transported = directions.to(device) @ jacobian.float().to(device).T
        decoded = {}
        for label, vectors in (("jacobian_lens", transported), ("direct_unembedding_control", directions.to(device))):
            logits = head(norm(vectors.to(head.weight.dtype))).float()
            rows = []
            for f, scores in zip(features, logits):
                def ranking(largest, scores=scores):
                    values, ids = scores.topk(top_k, largest=largest)
                    return [{"token_id": int(i), "score": float(v),
                             **({"text": tokenizer.decode([int(i)])} if tokenizer is not None else {})}
                            for v, i in zip(values, ids)]
                rows.append({"feature_id": f, "positive": ranking(True), "negative": ranking(False)})
            decoded[label] = rows
    return {"dictionary_id": dictionary.metadata["dictionary_id"], "hook": dictionary.metadata["hook"],
            "readout": "final_norm(J @ original-coordinate decoder direction), then LM head",
            "interpretation": "auxiliary semantic ranking; neither feature formation nor causal function", **decoded}


def output_link(model, dictionary, records, features, *, split="discovery", dose=1e-3, max_length=8192):
    """Exact context-specific dY/dh projected onto decoder directions + central FD.

    Y is full-response mean logp; all frozen activation positions receive the
    same additive coefficient. No vocabulary lens is substituted for dY/dh.
    """
    if not math.isfinite(dose) or dose <= 0 or split not in ("validation", "discovery", "confirmation"):
        raise ValueError("invalid output-link dose or split")
    if {r["bank_id"] for r in records} != {dictionary.metadata["bank_id"]}:
        raise ValueError("output-link bank mismatch")
    if not features or any(type(f) is not int or not 0 <= f < len(dictionary.W_dec) for f in features):
        raise ValueError("invalid output-link features")
    model.eval()
    module = model.get_submodule(dictionary.metadata["hook"])
    result = []
    for row in records:
        if row["split"] != split:
            continue
        captured = []

        def capture(_module, _args, output, captured=captured):
            captured.append(hidden(output))

        handle = module.register_forward_hook(capture)
        try:
            baseline = token_statistics(model, row, max_length=max_length, entropy=False)[0].mean()
        finally:
            handle.remove()
        if len(captured) != 1:
            raise ValueError("output hook must run once")
        grad = torch.autograd.grad(baseline, captured[0])[0][0, row["activation_positions"]].float().detach()
        baseline_value = float(baseline.detach())
        del baseline, captured[:]
        for feature in features:
            direction = dictionary.W_dec[feature] * dictionary.scale
            expected = float((grad * direction).sum())
            values = []
            for sign in (-1., 1.):
                def patch(_module, _args, output, sign=sign, row=row, direction=direction):
                    h = hidden(output)
                    edited = h.clone()
                    edited[0, row["activation_positions"]] += (sign * dose * direction).to(h)
                    return (edited, *output[1:]) if isinstance(output, tuple) else edited

                handle = module.register_forward_hook(patch)
                try:
                    with torch.no_grad():
                        values.append(float(token_statistics(model, row, max_length=max_length, entropy=False)[0].mean()))
                finally:
                    handle.remove()
            measured = (values[1] - values[0]) / (2 * dose)
            result.append({"sample_id": row["sample_id"], "response_id": row["response_id"], "feature_id": feature,
                           "baseline_mean_logp": baseline_value, "projected_jacobian": expected,
                           "finite_difference": measured, "absolute_error": abs(measured - expected),
                           "positions": len(row["activation_positions"])})
    if not result:
        raise ValueError("no output-link rows")
    return {"dictionary_id": dictionary.metadata["dictionary_id"], "bank_id": dictionary.metadata["bank_id"],
            "split": split, "dose": dose, "records": result,
            "scope": "fixed checkpoint/readout, additive coefficient at frozen positions, full-response mean logp"}


def pathway_report(positive, matched):
    """Paired data-treatment x feature-intervention difference, by held-out question."""
    for key in ("dictionary_id", "bank_id", "split", "mode", "features", "feature_scale", "scope"):
        if positive.get(key) != matched.get(key):
            raise ValueError(f"pathway interventions differ in {key}")
    if positive["mode"] != "feature-scale" or not positive["features"]:
        raise ValueError("pathway test requires a fixed feature-scale intervention")
    left = {r["response_id"]: r for r in positive["records"]}
    right = {r["response_id"]: r for r in matched["records"]}
    if not left or left.keys() != right.keys() or len(left) != len(positive["records"]) or len(right) != len(matched["records"]):
        raise ValueError("pathway requires unique aligned response IDs")
    rows = []
    for response_id, p in left.items():
        m = right[response_id]
        if p["sample_id"] != m["sample_id"] or p["difficulty_initial"] != m["difficulty_initial"]:
            raise ValueError("pathway sample identity mismatch")
        intact = p["baseline_mean_logp"] - m["baseline_mean_logp"]
        ablated = p["changed_mean_logp"] - m["changed_mean_logp"]
        rows.append({"sample_id": p["sample_id"], "response_id": response_id,
                     "intact_treatment_effect": intact, "intervened_treatment_effect": ablated,
                     "pathway_interaction": intact - ablated})
    counts = Counter(r["sample_id"] for r in rows)
    mean = sum(r["pathway_interaction"] / counts[r["sample_id"]] for r in rows) / len(counts)
    return {"dictionary_id": positive["dictionary_id"], "bank_id": positive["bank_id"],
            "questions": len(counts), "mean_pathway_interaction": mean, "records": rows,
            "interpretation": "evaluation-time feature dependence; not a unique training mediator"}
