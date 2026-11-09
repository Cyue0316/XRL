"""Question-diverse activation examples with matched low-activation controls."""
from __future__ import annotations

import numpy as np
import torch


def context_cards(dictionary, cache, records, features, tokenizer, *, split, segment, count, position_bins, context_tokens):
    if split != "discovery":
        raise ValueError("interpretation examples must come from discovery")
    bank = {r["response_id"]: r for r in records}
    high = {f: {} for f in features}
    low = {f: {} for f in features}
    with torch.inference_mode():
        for row in cache.index:
            if row["split"] != split:
                continue
            source = bank[row["response_id"]]
            indices = [i for i, s in enumerate(row["activation_segments"]) if s == segment]
            if not indices:
                continue
            h = torch.tensor(np.array(cache.read(row)[indices], copy=True), device=dictionary.W_dec.device)
            values = dictionary.encode(h)[:, features].cpu().numpy()
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("invalid SAE activations for context cards")
            for local, index in enumerate(indices):
                position = row["activation_positions"][index]
                relative = max(0, position - source["response_start"]) / max(1, len(source["input_ids"]) - source["response_start"])
                bucket = min(position_bins - 1, int(relative * position_bins))
                cell = row["difficulty_initial"], segment, bucket
                prefix = source["input_ids"][max(0, position - context_tokens):position]
                token = source["input_ids"][position:position + 1]
                suffix = source["input_ids"][position + 1:position + 1 + context_tokens]
                example = {"sample_id": row["sample_id"], "response_id": row["response_id"],
                           "difficulty_initial": cell[0], "segment": segment, "position_bin": bucket,
                           "position": position, "prefix_ids": prefix, "token_ids": token, "suffix_ids": suffix}
                for column, feature in enumerate(features):
                    item = {**example, "activation": float(values[local, column])}
                    question = item["sample_id"]
                    old = high[feature].get(question)
                    if old is None or item["activation"] > old["activation"]:
                        high[feature][question] = item
                    cell_low = low[feature].setdefault(cell, {})
                    old = cell_low.get(question)
                    if old is None or item["activation"] < old["activation"]:
                        cell_low[question] = item
    cards = []
    for feature in features:
        examples = sorted((r for r in high[feature].values() if r["activation"] > 0),
                          key=lambda r: (-r["activation"], r["sample_id"], r["response_id"], r["position"]))[:count]
        used = {r["sample_id"] for r in examples}
        pairs = []
        for example in examples:
            cell = example["difficulty_initial"], example["segment"], example["position_bin"]
            controls = sorted((r for q, r in low[feature][cell].items()
                               if q not in used and r["activation"] < example["activation"]),
                              key=lambda r: (r["activation"], r["sample_id"], r["response_id"], r["position"]))
            control = controls[0] if controls else None
            if control:
                used.add(control["sample_id"])
            for item in (example, control):
                if item is not None:
                    for name in ("prefix", "token", "suffix"):
                        item[name] = tokenizer.decode(item[name + "_ids"], skip_special_tokens=False)
            pairs.append({"high": example, "low": control,
                          "missing_control": None if control else "no distinct-question lower activation in the same cell"})
        cards.append({"feature_id": feature, "examples": pairs,
                      "positive_questions": sum(r["activation"] > 0 for r in high[feature].values()),
                      "candidate_label": None})
    return {"cards": cards, "split": split, "segment": segment,
            "matching": "difficulty_initial x segment x relative-response-position bin; distinct questions",
            "scope": "descriptive examples; suffix shown for interpretation only, never used for intervention masks"}
