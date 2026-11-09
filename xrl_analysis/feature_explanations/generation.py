"""Optional paired free generation on explicitly supplied held-out math prompts."""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.mechanisms.rollout import SamplingSpec, generate_tokens, math_verifier


def freeze_generation(config, bank, base, split, tokenizer_id):
    if config is None:
        return None
    if not isinstance(config, dict) or set(config) - {"prompts", "excluded_prompts", "samples_per_prompt", "seed", "sampling"}:
        raise ValueError("unknown free-generation configuration")
    if split not in ("validation", "confirmation"):
        raise ValueError("free generation requires held-out prompts")
    paths = []

    def read(name, required=True):
        if name not in config and not required:
            return []
        value = config.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"generation.{name} needs an explicit JSONL path")
        path = (Path(base) / Path(value).expanduser()).resolve(strict=True)
        paths.append(str(path))
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        for row in rows:
            if any(not isinstance(row.get(k), str) or not row[k] for k in
                   ("sample_id", "family_id", "tokenizer_id")):
                raise ValueError("generation prompt needs sample/family/tokenizer identities")
            if row["tokenizer_id"] != tokenizer_id:
                raise ValueError("generation tokenizer mismatch")
            ids = row.get("prompt_ids")
            if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError("generation prompts need frozen nonnegative integer token IDs")
        return rows

    prompts, exclusions = read("prompts"), read("excluded_prompts", False)
    if not prompts or len({p["sample_id"] for p in prompts}) != len(prompts):
        raise ValueError("generation prompts must contain unique question IDs")
    excluded_ids = {r["sample_id"] for r in exclusions}
    excluded_families = {r["family_id"] for r in exclusions}
    excluded_tokens = {tuple(r["prompt_ids"]) for r in exclusions}
    for prompt in prompts:
        if not isinstance(prompt.get("ground_truth"), str) or not prompt["ground_truth"].strip():
            raise ValueError("free generation needs explicit ground truth")
        if not any(r["split"] == split and all(prompt.get(k) == r[k] for k in
                   ("sample_id", "family_id", "tokenizer_id", "difficulty_initial")) and
                   prompt["prompt_ids"] == r["input_ids"][:r["response_start"]] for r in bank):
            raise ValueError("generation prompt differs from the frozen held-out bank")
        if (prompt["sample_id"] in excluded_ids or prompt["family_id"] in excluded_families or
                tuple(prompt["prompt_ids"]) in excluded_tokens):
            raise ValueError("generation prompt overlaps supplied training exclusions")
    count, seed = config.get("samples_per_prompt", 8), config.get("seed", 42)
    if type(count) is not int or count < 1 or type(seed) is not int or seed < 0:
        raise ValueError("invalid free-generation count/seed")
    raw = config.get("sampling", {})
    if not isinstance(raw, dict) or set(raw) - {"max_new_tokens", "max_length", "temperature", "top_p", "top_k"}:
        raise ValueError("invalid sampling options")
    sampling = SamplingSpec(**raw)
    if type(sampling.max_length) is not int or any(len(p["prompt_ids"]) + sampling.max_new_tokens > sampling.max_length for p in prompts):
        raise ValueError("free-generation budget exceeds max_length; no truncation")
    return {"prompts": prompts, "input_paths": paths, "samples_per_prompt": count, "seed": seed,
            "sampling": asdict(sampling), "audit": {"split": split, "heldout_membership_checked": True,
            "training_overlap_checked": bool(exclusions), "excluded_questions": len(exclusions),
            "scope": "exact sample/family/token matches against supplied exclusions; semantic deduplication and exclusion completeness not audited"}}


def evaluate_generation(model, tokenizer, dictionary, features, controls, scales, config, *, grader=None):
    # An unavailable verifier is an error before sampling, never an all-zero score.
    grader = math_verifier() if grader is None else grader
    sampling = SamplingSpec(**config["sampling"])
    conditions = [{"role": "intact", "feature_id": None, "scale": None}]
    conditions += [{"role": role, "feature_id": f, "scale": scale} for f, role in
                   [(f, "target") for f in features] + [(c["control"], "control") for c in controls if c["control"] is not None]
                   for scale in scales]
    baseline, results = {}, []
    self_patch_valid = True
    for condition in conditions:
        records = []
        for prompt in config["prompts"]:
            for index in range(config["samples_per_prompt"]):
                seed = int(canonical_fingerprint([config["seed"], prompt["sample_id"], index])[:15], 16)
                kwargs = {} if condition["feature_id"] is None else {
                    "dictionary": dictionary, "features": [condition["feature_id"]], "feature_scale": condition["scale"]}
                ids = generate_tokens(model, prompt["prompt_ids"], tokenizer, sampling, seed, **kwargs)
                text = tokenizer.decode(ids, skip_special_tokens=True)
                score = float(grader(text, prompt["ground_truth"]))
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("invalid math verifier score")
                key = prompt["sample_id"], index
                if condition["feature_id"] is None:
                    baseline[key] = ids, score
                if condition["scale"] == 1 and ids != baseline[key][0]:
                    self_patch_valid = False
                records.append({"sample_id": key[0], "difficulty_initial": prompt["difficulty_initial"],
                                "sample_index": index, "seed": seed, "token_ids": ids, "text": text,
                                "score": score, "paired_delta_score": score - baseline[key][1],
                                "truncated": len(ids) == sampling.max_new_tokens and ids[-1] != tokenizer.eos_token_id})
        # Every question has the same sample count, hence this is equal-question weighted.
        results.append({**condition, "mean_score": sum(r["score"] for r in records) / len(records),
                        "paired_delta_score": sum(r["paired_delta_score"] for r in records) / len(records), "records": records})
    return {"conditions": results, "self_patch_valid": self_patch_valid, "audit": config["audit"],
            "scope": "descriptive paired math-verifier scores with shared seeds; no confidence intervals or proof of a named behavior",
            "mask": "visible generated prefix plus final prompt token; no teacher-response masks"}
