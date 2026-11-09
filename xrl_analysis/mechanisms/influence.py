"""Feature-target gradient attribution and an explicitly local curvature control."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch

from xrl_analysis.mechanisms.objective import losses
from xrl_analysis.mechanisms.targets import add_gradients, dot


def loss_gradient(model, named, rows, contract, component="total", max_length=8192):
    if component not in ("task", "kl", "entropy", "total"):
        raise ValueError("invalid gradient component")
    if component == "entropy" and contract.entropy_coefficient == 0:
        # The entropy term is -c_e*H scaled by c_e==0, so its loss and gradient
        # are identically zero; `losses` already reduces the graph to logp*0.
        # Reporting exact zeros skips one full backward per row at no semantic change.
        return 0., {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named.items()}
    result = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named.items()}
    value = 0.
    for terms, _ in losses(model, rows, contract, max_length=max_length):
        gradients = torch.autograd.grad(terms[component], tuple(named.values()), allow_unused=True)
        add_gradients(result, gradients, named)
        value += float(terms[component].detach())
    return value, result


def conjugate_gradient(operator, rhs, *, tolerance=1e-5, max_iterations=100):
    if tolerance <= 0 or not math.isfinite(tolerance) or max_iterations < 1:
        raise ValueError("invalid CG settings")
    solution = torch.zeros_like(rhs)
    residual = rhs.clone()
    direction = residual.clone()
    initial = float(residual.norm())
    if initial == 0:
        raise ValueError("zero target gradient; curvature attribution is unresolved")
    squared = torch.dot(residual, residual)
    for iteration in range(max_iterations):
        mapped = operator(direction)
        curvature = torch.dot(direction, mapped)
        if not torch.isfinite(mapped).all() or curvature <= 0:
            raise ValueError("nonpositive curvature; increase pre-registered damping or change the declared curvature control")
        alpha = squared / curvature
        solution = solution + alpha * direction
        residual = residual - alpha * mapped
        relative = float(residual.norm()) / initial
        if relative <= tolerance:
            # Verify the actual system residual, not just the CG recurrence.
            actual = float((operator(solution) - rhs).norm()) / initial
            if actual > tolerance * 2:
                raise ValueError("CG recurrence converged but actual residual did not")
            return solution, {"iterations": iteration + 1, "relative_residual": actual}
        next_squared = torch.dot(residual, residual)
        direction = residual + (next_squared / squared) * direction
        squared = next_squared
    raise ValueError(f"curvature solve failed to converge in {max_iterations} iterations")


def curvature_target(model, named, groups, contract, target_gradient, *, damping, max_parameters=2_000_000,
                     tolerance=1e-4, max_iterations=50, max_length=8192):
    """Solve (H+lambda I)v=grad(F), H from a frozen GRPO group buffer.

    This is NOT EKFAC or a stationary online-RL causal claim. The frozen PPO
    objective can be indefinite/nonsmooth; fail closed when CG is invalid.
    """
    if not math.isfinite(damping) or damping <= 0 or not groups:
        raise ValueError("positive explicit damping and a nonempty curvature buffer required")
    sizes = [p.numel() for p in named.values()]
    if sum(sizes) > max_parameters:
        raise ValueError("curvature scope exceeds max_parameters; explicitly select and audit a smaller scope")
    rhs = torch.cat([target_gradient[n].reshape(-1).double() for n in named])

    def operator(vector):
        chunks = vector.split(sizes)
        directions = [x.reshape_as(p).to(p) for x, p in zip(chunks, named.values())]
        accumulated = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named.items()}
        for rows in groups.values():
            for terms, _ in losses(model, rows, contract, max_length=max_length):
                first = torch.autograd.grad(terms["total"] / len(groups), tuple(named.values()), create_graph=True, allow_unused=True)
                pieces = [(g * d).sum() for g, d in zip(first, directions) if g is not None and g.requires_grad]
                if pieces:
                    second = torch.autograd.grad(sum(pieces), tuple(named.values()), allow_unused=True)
                    add_gradients(accumulated, second, named)
        result = torch.cat([accumulated[n].reshape(-1).double() for n in named])
        return result + damping * vector

    solved, metrics = conjugate_gradient(operator, rhs, tolerance=tolerance, max_iterations=max_iterations)
    result = {n: chunk.reshape_as(p).float() for (n, p), chunk in zip(named.items(), solved.split(sizes))}
    return result, {**metrics, "damping": damping, "curvature_groups": list(groups),
                    "curvature": "Hessian of mean frozen-group GRPO objective + damping I",
                    "interpretation": "local upweighting surrogate; not actual Adam displacement"}


def score_groups(model, named, groups, contract, target, *, learning_rate=1e-6,
                 curvature_groups=None, damping=None, max_parameters=2_000_000, max_length=8192,
                 precomputed_gradient=None):
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("positive learning rate required")
    if precomputed_gradient is None:
        baseline, gradient = target.gradient(model, named, max_length)
    else:
        # A verified frozen gradient from save_gradient; sharded scoring shares
        # one exact vector instead of recomputing it in every shard process.
        baseline, gradient = precomputed_gradient
    adjusted, curvature = None, None
    if curvature_groups is not None:
        adjusted, curvature = curvature_target(model, named, curvature_groups, contract, gradient,
                                               damping=damping, max_parameters=max_parameters, max_length=max_length)
    target_norm = math.sqrt(dot(gradient, gradient))
    records = []
    for group_id, rows in groups.items():
        components = {}
        for component in ("task", "kl", "entropy", "total"):
            value, g = loss_gradient(model, named, rows, contract, component, max_length)
            inner = dot(gradient, g)
            norm = math.sqrt(dot(g, g))
            components[component] = {"loss": value, "local_sgd": -learning_rate * inner,
                                      "gradient_norm": norm,
                                      "negative_cosine": -inner / (norm * target_norm) if norm * target_norm > 0 else None}
            if adjusted is not None:
                components[component]["curvature_upweighting"] = -dot(adjusted, g)
        first = rows[0]
        records.append({"group_id": group_id, "sample_id": first["sample_id"], "family_id": first["family_id"],
                        "difficulty_initial": first["difficulty_initial"], "phase": first["phase"],
                        "rollout_seed": first["rollout_seed"], "reward_mean": float(np.mean([r["reward"] for r in rows])),
                        "mixed_reward_group": len({r["reward"] for r in rows}) > 1,
                        "mean_response_tokens": float(np.mean([sum(r["response_mask"]) for r in rows])),
                        "components": components})
    by_sample = defaultdict(list)
    for row in records:
        by_sample[row["sample_id"]].append(row)
    summary = []
    for sample, values in sorted(by_sample.items()):
        scores = np.array([v["components"]["total"]["local_sgd"] for v in values])
        summary.append({"sample_id": sample, "family_id": values[0]["family_id"],
                        "difficulty_initial": values[0]["difficulty_initial"], "groups": len(values),
                        "mean_score": float(scores.mean()), "score_std": float(scores.std(ddof=1)) if len(values) > 1 else None,
                        "mean_gradient_norm": float(np.mean([v["components"]["total"]["gradient_norm"] for v in values])),
                        "mean_reward": float(np.mean([v["reward_mean"] for v in values])),
                        "mixed_group_rate": float(np.mean([v["mixed_reward_group"] for v in values])),
                        "mean_response_tokens": float(np.mean([v["mean_response_tokens"] for v in values]))})
    return {"target": target.definition, "baseline": baseline, "parameter_names": list(named),
            "target_gradient_norm": target_norm, "learning_rate": learning_rate, "curvature": curvature,
            "group_records": records, "sample_summary": summary,
            "interpretation": "positive predicts increased frozen target, not improved accuracy; isolated group normalization"}


def select_controls(report, *, count=1, norm_ratio=1.25, reward_tolerance=.15, mixed_tolerance=.25,
                    length_ratio=1.5, zero_score_fraction=.2, seed=42):
    """Within-layer matched candidates; emit missing cells instead of inventing controls."""
    if count < 1 or norm_ratio < 1 or length_ratio < 1 or not 0 <= zero_score_fraction < 1:
        raise ValueError("invalid matching settings")
    rng = np.random.default_rng(seed)
    selected, missing = [], []
    cells = defaultdict(list)
    for row in report["sample_summary"]:
        cells[row["difficulty_initial"]].append(row)
    for difficulty, rows in sorted(cells.items()):
        positive = sorted([r for r in rows if r["mean_score"] > 0 and r["mean_gradient_norm"] > 0], key=lambda r: -r["mean_score"])[:count]
        if len(positive) < count:
            missing.append({"difficulty_initial": difficulty, "condition": "positive", "missing": count - len(positive)})
        used = {r["sample_id"] for r in positive}
        for candidate in positive:
            selected.append({"condition": "positive", "matched_to": candidate["sample_id"], **candidate})
            pool = [r for r in rows if r["sample_id"] not in used and r["family_id"] != candidate["family_id"] and
                    0 < r["mean_gradient_norm"] and
                    1 / norm_ratio <= r["mean_gradient_norm"] / candidate["mean_gradient_norm"] <= norm_ratio and
                    abs(r["mean_reward"] - candidate["mean_reward"]) <= reward_tolerance and
                    abs(r["mixed_group_rate"] - candidate["mixed_group_rate"]) <= mixed_tolerance and
                    1 / length_ratio <= r["mean_response_tokens"] / candidate["mean_response_tokens"] <= length_ratio]
            for condition in ("norm-matched", "negative", "random-matched"):
                eligible = [r for r in pool if r["sample_id"] not in used]
                if condition == "norm-matched":
                    eligible = sorted([r for r in eligible if abs(r["mean_score"]) <= zero_score_fraction * candidate["mean_score"]], key=lambda r: abs(r["mean_score"]))
                elif condition == "negative":
                    eligible = sorted([r for r in eligible if r["mean_score"] < 0], key=lambda r: r["mean_score"])
                else:
                    rng.shuffle(eligible)
                if not eligible:
                    missing.append({"difficulty_initial": difficulty, "condition": condition, "matched_to": candidate["sample_id"]})
                else:
                    chosen = eligible[0]
                    used.add(chosen["sample_id"])
                    selected.append({"condition": condition, "matched_to": candidate["sample_id"], **chosen})
    return {"target_id": report["target"]["target_id"], "selected": selected, "missing_cells": missing,
            "seed": seed, "status": "discovery shortlist; requires new-group calibration before confirmation",
            "matching": {"norm_ratio": norm_ratio, "reward_tolerance": reward_tolerance, "mixed_tolerance": mixed_tolerance,
                         "length_ratio": length_ratio, "zero_score_fraction": zero_score_fraction}}
