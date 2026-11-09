"""Fresh HF sampling and the repository's MATH verifier, with full group capture."""
from __future__ import annotations

import importlib.util
import math
from dataclasses import asdict, dataclass

import torch

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.mechanisms.contracts import group_advantages, validate_groups
from xrl_analysis.mechanisms.objective import token_statistics
from xrl_analysis.output_dynamics import DIFFICULTY_ORDER
from xrl_analysis.sae.model_io import hidden
from xrl_analysis.third_party import REPO_ROOT


@dataclass(frozen=True)
class SamplingSpec:
    max_new_tokens: int = 2048
    max_length: int = 8192
    temperature: float = 1.
    top_p: float = 1.
    top_k: int = 0

    def __post_init__(self):
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1 or self.max_length <= self.max_new_tokens:
            raise ValueError("invalid sampling length budget")
        if not math.isfinite(self.temperature) or self.temperature <= 0 or self.top_p != 1. or self.top_k != 0:
            raise ValueError("GRPO bridge requires positive temperature, top_p=1 and top_k=0 (unrestricted)")


def validate_prompts(prompts, *, bank=()):
    if not prompts or len({r["sample_id"] for r in prompts}) != len(prompts):
        raise ValueError("need unique training prompt IDs")
    for p in prompts:
        for field in ("sample_id", "family_id", "tokenizer_id", "ground_truth"):
            if not isinstance(p.get(field), str) or not p[field]:
                raise ValueError(f"prompt needs {field}")
        if p.get("difficulty_initial") not in DIFFICULTY_ORDER:
            raise ValueError("prompt needs frozen five-layer difficulty")
        ids = p.get("prompt_ids")
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("prompt_ids must be pretokenized with the frozen template")
        if any(p["sample_id"] == r["sample_id"] or p["family_id"] == r["family_id"] or
               p["prompt_ids"] == r["input_ids"][:r["response_start"]] for r in bank):
            raise ValueError("training prompt overlaps observation bank")
    tokenizers = {p["tokenizer_id"] for p in prompts}
    if len(tokenizers) != 1 or (bank and tokenizers != {r["tokenizer_id"] for r in bank}):
        raise ValueError("prompt tokenizer contract mismatch")


def audit_evaluation_prompts(prompts, bank, split, excluded_prompts=()):
    """Audit evaluation membership without rejecting its legitimate bank rows.

    This checks exact sample/family identities and frozen prompt tokens. Semantic
    near-duplicate detection and completeness of the training exclusion list are
    caller responsibilities; absence of a bank/exclusion list is explicit.
    """
    if split not in ("validation", "confirmation"):
        raise ValueError("generation evaluation needs validation or confirmation split")
    validate_prompts(prompts)
    excluded_prompts = list(excluded_prompts)
    for row in excluded_prompts:
        validate_prompts([row])
    tokenizer_id = prompts[0]["tokenizer_id"]
    if any(row["tokenizer_id"] != tokenizer_id for row in excluded_prompts):
        raise ValueError("evaluation and excluded training tokenizer contracts differ")
    bank_id = None
    if bank:
        bank_ids = {row["bank_id"] for row in bank}
        if len(bank_ids) != 1 or {row["tokenizer_id"] for row in bank} != {tokenizer_id}:
            raise ValueError("evaluation bank/tokenizer contract mismatch")
        bank_id = next(iter(bank_ids))
        heldout = {}
        for row in bank:
            if row["split"] == split:
                heldout.setdefault(row["sample_id"], []).append(row)
        for prompt in prompts:
            candidates = heldout.get(prompt["sample_id"], ())
            if not candidates:
                raise ValueError(f"evaluation sample {prompt['sample_id']} is not in bank split {split}")
            if not any(all(prompt[key] == row[key] for key in
                           ("family_id", "tokenizer_id", "difficulty_initial")) and
                       prompt["prompt_ids"] == row["input_ids"][:row["response_start"]]
                       for row in candidates):
                raise ValueError(f"evaluation sample {prompt['sample_id']} differs from its frozen bank prompt")
    excluded_ids = {row["sample_id"] for row in excluded_prompts}
    excluded_families = {row["family_id"] for row in excluded_prompts}
    excluded_tokens = {tuple(row["prompt_ids"]) for row in excluded_prompts}
    for prompt in prompts:
        if (prompt["sample_id"] in excluded_ids or prompt["family_id"] in excluded_families or
                tuple(prompt["prompt_ids"]) in excluded_tokens):
            raise ValueError(f"evaluation sample {prompt['sample_id']} overlaps excluded training prompts")
    missing = []
    if not bank:
        missing.append("no bank supplied; held-out split membership not audited")
    if not excluded_prompts:
        missing.append("no excluded training prompts supplied; training overlap not audited")
    return {"status": "incomplete" if missing else "complete", "bank_id": bank_id, "split": split,
            "heldout_membership_checked": bool(bank), "training_overlap_checked": bool(excluded_prompts),
            "questions": len(prompts), "excluded_training_prompts": len(excluded_prompts),
            "evaluation_prompts_hash": canonical_fingerprint(prompts),
            "excluded_prompts_hash": canonical_fingerprint(excluded_prompts),
            "overlap_keys": ["sample_id", "family_id", "prompt_ids"], "missing_checks": missing,
            "scope": "exact identities/tokens against supplied training exclusions; semantic deduplication not audited"}


def math_verifier():
    # Check the optional dependency BEFORE entering the vendor's exception-to-0
    # grading path; unavailable graders must never become all-zero rewards.
    import math_verify  # noqa: F401

    source = REPO_ROOT / "verl/utils/reward_score/math_verify.py"
    spec = importlib.util.spec_from_file_location("_xrl_math_verifier", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_score


def generate_tokens(model, prompt_ids, tokenizer, sampling, seed, *, dictionary=None, features=(), feature_scale=1.):
    from transformers import GenerationConfig

    if len(prompt_ids) + sampling.max_new_tokens > sampling.max_length:
        raise ValueError("prompt + generation budget exceeds max_length; no silent truncation")
    device = next(model.parameters()).device
    if device.type not in ("cpu", "cuda"):
        raise ValueError("deterministic sampling bridge supports cpu/cuda")
    if not math.isfinite(feature_scale):
        raise ValueError("finite intervention dose required")
    x = torch.tensor([prompt_ids], device=device)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("tokenizer must define eos_token_id")
    config = GenerationConfig(do_sample=True, temperature=sampling.temperature, top_p=1., top_k=0,
                              max_new_tokens=sampling.max_new_tokens, eos_token_id=eos,
                              pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos,
                              use_cache=False, num_return_sequences=1)
    handle = None
    if dictionary is not None:
        if not features:
            raise ValueError("generation intervention needs feature IDs")

        def patch(_module, _args, output):
            h = hidden(output)
            edited = h.clone()
            # Only the visible prefix, including the final prompt token. No
            # teacher answer, future correctness, or fixed-response position map.
            edited[:, len(prompt_ids) - 1:] = dictionary.patch(h[:, len(prompt_ids) - 1:].float(), features, scale=feature_scale).to(h)
            return (edited, *output[1:]) if isinstance(output, tuple) else edited

        handle = model.get_submodule(dictionary.metadata["hook"]).register_forward_hook(patch)
    model.eval()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed_all(seed)
            # use_model_defaults=False: transformers>=4.50 otherwise replaces every field
            # left at its library default (temperature=1, top_p=1, repetition_penalty=1)
            # with the checkpoint's generation_config.json, silently changing the
            # sampler away from SamplingSpec (and off-policy w.r.t. old_log_probs).
            result = model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=config,
                                    use_model_defaults=False)[0].tolist()
    finally:
        if handle is not None:
            handle.remove()
    response = result[len(prompt_ids):]
    if not response:
        raise ValueError("empty generated response")
    return response


def sample_group(model, reference, prompt, tokenizer, contract, sampling, *, seed, group_id,
                 actor_id, reference_id, phase, grader, sampler=generate_tokens):
    if sampling.temperature != contract.temperature:
        raise ValueError("sampling and loss temperatures differ")
    rows = []
    for i in range(contract.group_size):
        trajectory_seed = int(canonical_fingerprint([seed, i])[:15], 16)
        response = sampler(model, prompt["prompt_ids"], tokenizer, sampling, trajectory_seed)
        text = tokenizer.decode(response, skip_special_tokens=True)
        reward = float(grader(text, prompt["ground_truth"]))
        if not math.isfinite(reward):
            raise ValueError("nonfinite verifier output")
        row = {"sample_id": prompt["sample_id"], "family_id": prompt["family_id"],
               "difficulty_initial": prompt["difficulty_initial"], "tokenizer_id": prompt["tokenizer_id"],
               "group_id": group_id, "trajectory_id": f"{group_id}:{i}", "response_id": f"{group_id}:{i}",
               "actor_id": actor_id, "reference_id": reference_id, "phase": phase, "rollout_seed": seed,
               "trajectory_seed": trajectory_seed, "input_ids": prompt["prompt_ids"] + response,
               "response_start": len(prompt["prompt_ids"]), "response_mask": [1] * len(response),
               "reward": reward, "generated_text": text, "ground_truth": prompt["ground_truth"],
               "ended_with_eos": response[-1] == tokenizer.eos_token_id,
               "truncated": len(response) == sampling.max_new_tokens and response[-1] != tokenizer.eos_token_id}
        with torch.no_grad():
            row["old_log_probs"] = token_statistics(model, row, contract.temperature, sampling.max_length, entropy=False)[0].cpu().tolist()
            row["ref_log_probs"] = token_statistics(reference, row, contract.temperature, sampling.max_length, entropy=False)[0].cpu().tolist()
        rows.append(row)
    advantages = group_advantages([r["reward"] for r in rows], contract)
    for row, advantage in zip(rows, advantages):
        row["advantages"] = [float(advantage)] * len(row["response_mask"])
    validate_groups(rows, contract)
    return rows


def evaluate_generation(model, prompts, tokenizer, sampling, grader, *, seed, samples_per_prompt=32,
                        dictionary=None, features=(), feature_scale=1., bank=(), split="confirmation", excluded_prompts=()):
    if samples_per_prompt < 1:
        raise ValueError("positive evaluation sample count required")
    audit = audit_evaluation_prompts(prompts, bank, split, excluded_prompts)
    if dictionary is None and features:
        raise ValueError("generation feature IDs require a dictionary")
    if dictionary is not None and bank and dictionary.metadata["bank_id"] != audit["bank_id"]:
        raise ValueError("generation dictionary and evaluation bank differ")
    rows = []
    for prompt in prompts:
        rewards = []
        for i in range(samples_per_prompt):
            sample_seed = int(canonical_fingerprint([seed, prompt["sample_id"], i])[:15], 16)
            response = generate_tokens(model, prompt["prompt_ids"], tokenizer, sampling, sample_seed,
                                       dictionary=dictionary, features=features, feature_scale=feature_scale)
            text = tokenizer.decode(response, skip_special_tokens=True)
            reward = float(grader(text, prompt["ground_truth"]))
            if not math.isfinite(reward):
                raise ValueError("nonfinite evaluation reward")
            rewards.append(reward)
            ended_with_eos = response[-1] == tokenizer.eos_token_id
            rows.append({"sample_id": prompt["sample_id"], "family_id": prompt["family_id"],
                         "difficulty_initial": prompt["difficulty_initial"], "sample_index": i, "seed": sample_seed,
                         "reward": reward, "response_ids": response, "text": text,
                         "ended_with_eos": ended_with_eos,
                         "truncated": len(response) == sampling.max_new_tokens and not ended_with_eos,
                         "generated_tokens": len(response)})
    means = [sum(r["reward"] for r in rows if r["sample_id"] == p["sample_id"]) / samples_per_prompt for p in prompts]
    if not means:
        raise ValueError("empty evaluation prompts")
    return {"mean_sample_success_rate": sum(means) / len(means), "samples_per_prompt": samples_per_prompt,
            "questions": len(prompts), "records": rows, "seed": seed,
            "features": list(features), "feature_scale": feature_scale,
            "intervention": "visible-prefix feature scale" if dictionary is not None else "intact",
            "bank_id": audit["bank_id"], "split": split, "leakage_audit": audit,
            "dictionary_id": dictionary.metadata["dictionary_id"] if dictionary is not None else None,
            "dictionary_bank_id": dictionary.metadata["bank_id"] if dictionary is not None else None,
            "hook": dictionary.metadata["hook"] if dictionary is not None else None,
            "sampling": asdict(sampling), "evaluation_prompts_hash": canonical_fingerprint(prompts),
            "patch_scope": "last prompt token and all visible response-prefix tokens; residual-preserving; no KV cache"
                           if dictionary is not None else "none; intact generation; no KV cache",
            "metric": "mean reward per sample, question-balanced; not pass@k"}
