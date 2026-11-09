# PPO/KL expressions adapted from verl/trainer/ppo/core_algos.py (Apache-2.0).
# Copyright 2024 Bytedance Ltd. and/or its affiliates.
"""Single-device GRPO replay with explicit actor microbatch denominators.

No dependency on Ray/FSDP. Numerical parity with the repository actor objective
is tested; this is a controlled HF restart, not historical distributed replay.
"""
from __future__ import annotations

import torch

from xrl_analysis.sae.model_io import inputs


def token_terms(logp, old, ref, advantage, entropy, contract):
    ratio = (logp - old).clamp(-20, 20).exp()
    first = -advantage * ratio
    second = -advantage * ratio.clamp(1 - contract.clip_low, 1 + contract.clip_high)
    clipped = torch.maximum(first, second)
    policy = torch.where(advantage < 0, torch.minimum(-advantage * contract.dual_clip, clipped), clipped)
    delta = logp - ref
    if contract.kl_type in ("kl", "k1"):
        kl = delta
    elif contract.kl_type == "abs":
        kl = delta.abs()
    elif contract.kl_type in ("mse", "k2"):
        kl = .5 * delta.square()
    else:
        reverse = (-delta).clamp(-20, 20)
        kl = (reverse.exp() - reverse - 1).clamp(-10, 10)
    return {"task": policy, "kl": kl * contract.kl_coefficient,
            "entropy": -entropy * contract.entropy_coefficient}, ratio, second > first


def token_statistics(model, row, temperature=1., max_length=8192, entropy=True):
    device = next(model.parameters()).device
    start = row["response_start"]
    row = {"response_id": row.get("trajectory_id", "unnamed-response"), **row}
    logits = model(**inputs(row, device, max_length)).logits[0, start - 1:-1].float() / temperature
    labels = torch.tensor(row["input_ids"][start:], device=device)
    logp = logits.gather(-1, labels[:, None]).squeeze(-1) - logits.logsumexp(-1)
    ent = (logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)) if entropy else logp * 0
    return logp, ent


def row_coefficients(rows, contract):
    """Scalar token weights BEFORE candidate upweighting; denominators stay fixed."""
    n = len(rows)
    if n == 0:
        raise ValueError("empty update batch")
    lengths = [sum(r["response_mask"]) for r in rows]
    if contract.accumulation == "global-tokens":
        return [1. / sum(lengths)] * n
    size = contract.micro_batch_size
    if n % size:
        raise ValueError("verl-static requires complete equal-size microbatches")
    result = []
    for offset in range(0, n, size):
        local = lengths[offset:offset + size]
        for length in local:
            if contract.loss_aggregation == "token-mean":
                value = size / n / sum(local)
            elif contract.loss_aggregation == "seq-mean-token-mean":
                value = 1. / n / length
            else:
                value = 1. / n
            result.append(value)
    return result


def losses(model, rows, contract, *, task_zero=False, task_weights=None, max_length=8192):
    """Yield weighted sequence objectives for memory-bounded backward accumulation."""
    for row, coefficient in zip(rows, row_coefficients(rows, contract)):
        logp, entropy = token_statistics(model, row, contract.temperature, max_length,
                                        entropy=contract.entropy_coefficient != 0)
        frozen = lambda key, row=row, device=logp.device: torch.tensor(row[key], dtype=torch.float32, device=device)
        adv = frozen("advantages") * (0. if task_zero else 1.)
        terms, ratio, clipped = token_terms(logp, frozen("old_log_probs"), frozen("ref_log_probs"), adv, entropy, contract)
        weight = 1. if task_weights is None else task_weights.get(row["group_id"], 1.)
        if not isinstance(weight, (int, float)) or not torch.isfinite(torch.tensor(weight)) or weight < 0:
            raise ValueError("task weights must be finite and nonnegative")
        mask = frozen("response_mask")
        terms["task"] = terms["task"] * weight
        scalars = {k: (v * mask).sum() * coefficient for k, v in terms.items()}
        scalars["total"] = sum(scalars.values())
        metrics = {"ratio_min": float(ratio[mask.bool()].detach().min()),
                   "ratio_max": float(ratio[mask.bool()].detach().max()),
                   "clip_fraction": float(clipped[mask.bool()].float().mean()),
                   "tokens": int(mask.sum())}
        yield scalars, metrics
