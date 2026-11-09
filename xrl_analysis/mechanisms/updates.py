"""Real SGD/Adam/AdamW updates, reversible branches and safe continuation state."""
from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.mechanisms.objective import losses
from xrl_analysis.mechanisms.targets import dot
from xrl_analysis.sae.data import digest, write_json


@dataclass(frozen=True)
class OptimizerSpec:
    kind: str = "adamw"
    lr: float = 1e-6
    betas: tuple[float, float] = (.9, .999)
    eps: float = 1e-8
    weight_decay: float = .01
    momentum: float = 0.
    grad_clip: float = 1.

    def __post_init__(self):
        if self.kind not in ("sgd", "adam", "adamw"):
            raise ValueError("optimizer must be sgd, adam or adamw")
        if any(not math.isfinite(v) or v <= 0 for v in (self.lr, self.eps, self.grad_clip)):
            raise ValueError("optimizer lr, eps and grad_clip must be finite positive")
        if len(self.betas) != 2 or any(not math.isfinite(v) or not 0 <= v < 1 for v in self.betas):
            raise ValueError("invalid Adam betas")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0 or not 0 <= self.momentum < 1:
            raise ValueError("invalid optimizer decay or momentum")

    def build(self, named):
        # Match the actor's fp32 master parameters; bf16-only Adam changes both
        # the effective displacement and moment precision.
        if any(p.dtype != torch.float32 for p in named.values()):
            raise ValueError("controlled updates require fp32 model parameters")
        kwargs = {"lr": self.lr, "weight_decay": self.weight_decay}
        if self.kind == "sgd":
            return torch.optim.SGD(named.values(), momentum=self.momentum, **kwargs)
        cls = torch.optim.AdamW if self.kind == "adamw" else torch.optim.Adam
        return cls(named.values(), betas=tuple(self.betas), eps=self.eps, foreach=False, **kwargs)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


class Anchor:
    def __init__(self, model, optimizer):
        self.model = cpu_tree(model.state_dict())
        self.optimizer = cpu_tree(optimizer.state_dict())

    def restore(self, model, optimizer):
        model.load_state_dict(self.model)
        optimizer.load_state_dict(cpu_tree(self.optimizer))
        model.zero_grad(set_to_none=True)
        model.eval()


def update(model, optimizer, named, rows, contract, spec, *, task_zero=False, task_weights=None, max_length=8192,
           target_gradient=None):
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    totals = {k: 0. for k in ("task", "kl", "entropy", "total")}
    ratios, clips = [], []
    for terms, metrics in losses(model, rows, contract, task_zero=task_zero, task_weights=task_weights, max_length=max_length):
        gradient = torch.autograd.grad(terms["total"], tuple(named.values()), allow_unused=True)
        for parameter, value in zip(named.values(), gradient):
            if value is not None:
                if not torch.isfinite(value).all():
                    raise ValueError("nonfinite update gradient")
                if parameter.grad is None:
                    parameter.grad = value.detach().clone()
                else:
                    parameter.grad.add_(value.detach())
        for key, term in terms.items():
            totals[key] += float(term.detach())
        ratios.extend([metrics["ratio_min"], metrics["ratio_max"]])
        clips.append(metrics["clip_fraction"])
    local_prediction = None
    if target_gradient is not None:
        local_prediction = -spec.lr * sum(float((target_gradient[n].double() * p.grad.detach().double().cpu()).sum())
                                         for n, p in named.items() if p.grad is not None)
    norm = torch.nn.utils.clip_grad_norm_(tuple(named.values()), spec.grad_clip, error_if_nonfinite=True)
    optimizer.step()  # task-zero still advances moments, decay and optimizer step.
    optimizer.zero_grad(set_to_none=True)
    return {"losses": totals, "gradient_norm": float(norm), "clipping_active": float(norm) > spec.grad_clip,
            "ratio_min": min(ratios), "ratio_max": max(ratios),
            "mean_sequence_clip_fraction": sum(clips) / len(clips), "optimizer_steps": 1,
            "local_sgd_predicted": local_prediction}


def displacement(named, original):
    return {n: p.detach().float().cpu() - original[n].float() for n, p in named.items()}


def calibrate(model, optimizer, named, groups, contract, spec, target, *, max_length=8192):
    """Every total/task-zero trial starts from the SAME model AND optimizer state."""
    anchor = Anchor(model, optimizer)
    baseline, gradient = target.gradient(model, named, max_length)
    records = []
    try:
        for group_id, rows in groups.items():
            branches = {}
            for name, zero in (("total", False), ("task_zero", True)):
                anchor.restore(model, optimizer)
                metrics = update(model, optimizer, named, rows, contract, spec, task_zero=zero,
                                 max_length=max_length, target_gradient=gradient)
                delta = displacement(named, anchor.model)
                predicted = dot(gradient, delta)
                observed = target.value(model, max_length)["value"] - baseline
                branches[name] = {"predicted": predicted, "observed": observed,
                                  "absolute_error": abs(predicted - observed),
                                  "update_norm": math.sqrt(dot(delta, delta)), **metrics}
                del delta
            total, null = branches["total"], branches["task_zero"]
            branches["task_conditional"] = {"predicted": total["predicted"] - null["predicted"],
                                            "observed": total["observed"] - null["observed"],
                                            "local_sgd_predicted": total["local_sgd_predicted"] - null["local_sgd_predicted"]}
            records.append({"group_id": group_id, "sample_id": rows[0]["sample_id"],
                            "rollout_seed": rows[0]["rollout_seed"], "branches": branches})
    finally:
        anchor.restore(model, optimizer)
    return {"target": target.definition, "baseline": baseline, "optimizer": asdict(spec),
            "parameter_names": list(named), "records": records, "summary": calibration_summary(records),
            "scope": "isolated full-group updates; task-conditional is a paired finite effect"}


def calibration_summary(records):
    def correlation(x, y):
        return float(torch.corrcoef(torch.stack([x, y]))[0, 1]) if len(x) > 1 and x.std() > 0 and y.std() > 0 else None

    def rank(x):
        return torch.tensor([float((x < value).sum()) + (float((x == value).sum()) - 1) / 2 for value in x], dtype=torch.float64)

    result = {}
    for branch in ("total", "task_zero", "task_conditional"):
        x = torch.tensor([r["branches"][branch]["predicted"] for r in records], dtype=torch.float64)
        y = torch.tensor([r["branches"][branch]["observed"] for r in records], dtype=torch.float64)
        informative = (x.abs() > 1e-12) & (y.abs() > 1e-12)
        result[branch] = {"groups": len(records), "mae": float((x - y).abs().mean()),
                          "informative_groups": int(informative.sum()),
                          "sign_agreement": float((x[informative].sign() == y[informative].sign()).double().mean()) if informative.any() else None,
                          "pearson": correlation(x, y), "spearman": correlation(rank(x), rank(y))}
        local = torch.tensor([r["branches"][branch]["local_sgd_predicted"] for r in records], dtype=torch.float64)
        result[branch]["local_sgd_mae"] = float((local - y).abs().mean())
        result[branch]["local_sgd_spearman"] = correlation(rank(local), rank(y))
    return result


def marginal(model, optimizer, named, rows, group_id, contract, spec, target, *, epsilons=(.01, .03), max_length=8192):
    if group_id not in {r["group_id"] for r in rows} or any(not math.isfinite(e) or not 0 < e < 1 for e in epsilons):
        raise ValueError("invalid marginal group or epsilon")
    anchor = Anchor(model, optimizer)
    results = []
    try:
        for epsilon in epsilons:
            values, metrics = [], []
            for sign in (-1., 1.):
                anchor.restore(model, optimizer)
                metrics.append(update(model, optimizer, named, rows, contract, spec,
                                      task_weights={group_id: 1 + sign * epsilon}, max_length=max_length))
                values.append(target.value(model, max_length)["value"])
            results.append({"epsilon": epsilon, "minus": values[0], "plus": values[1],
                            "central_difference": (values[1] - values[0]) / (2 * epsilon), "updates": metrics})
    finally:
        anchor.restore(model, optimizer)
    return {"target": target.definition, "group_id": group_id, "weight_scope": "task only; fixed batch denominators",
            "estimand": "within-background finite-update weight marginal, not isolated prompt effect", "checks": results}


def save_optimizer(directory, optimizer, named, spec, metadata):
    """JSON tree + safetensors; no pickled optimizer or executable classes."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    tensors = {}

    def encode(value):
        if isinstance(value, torch.Tensor):
            key = f"tensor_{len(tensors)}"
            tensors[key] = value.detach().cpu().contiguous()
            return {"tensor": key}
        if isinstance(value, dict):
            return {"dict": [[encode(k), encode(v)] for k, v in value.items()]}
        if isinstance(value, (tuple, list)):
            return {"tuple" if isinstance(value, tuple) else "list": [encode(v) for v in value]}
        if value is None or type(value) in (str, int, float, bool):
            return {"scalar": value}
        raise ValueError("unsupported optimizer state type")

    tree = encode(optimizer.state_dict())
    save_file(tensors, str(directory / "state.safetensors"))
    manifest = {"tree": tree, "optimizer": asdict(spec), "parameter_names": list(named),
                "sha256": digest(directory / "state.safetensors"), "metadata": metadata,
                "schedule": "constant learning rate", "schema_version": 1}
    manifest["state_id"] = canonical_fingerprint(manifest)
    write_json(directory / "state.json", manifest)
    return manifest


def load_optimizer(directory, optimizer, named, spec):
    from safetensors.torch import load_file

    directory = Path(directory)
    manifest = json.loads((directory / "state.json").read_text())
    if canonical_fingerprint({k: v for k, v in manifest.items() if k != "state_id"}) != manifest["state_id"]:
        raise ValueError("modified optimizer manifest")
    if digest(directory / "state.safetensors") != manifest["sha256"]:
        raise ValueError("modified optimizer tensors")
    if manifest["parameter_names"] != list(named) or canonical_fingerprint(manifest["optimizer"]) != canonical_fingerprint(asdict(spec)):
        raise ValueError("optimizer configuration or parameter scope mismatch")
    tensors = load_file(str(directory / "state.safetensors"))

    def decode(value):
        if len(value) != 1:
            raise ValueError("invalid optimizer tree")
        kind, content = next(iter(value.items()))
        if kind == "tensor":
            return tensors[content]
        if kind == "dict":
            return {decode(k): decode(v) for k, v in content}
        if kind in ("tuple", "list"):
            values = [decode(v) for v in content]
            return tuple(values) if kind == "tuple" else values
        if kind == "scalar" and (content is None or type(content) in (str, int, float, bool)):
            return content
        raise ValueError("unsupported optimizer tree node")

    optimizer.load_state_dict(decode(manifest["tree"]))
    for parameter, state in optimizer.state.items():
        for key, value in state.items():
            if isinstance(value, torch.Tensor) and (not torch.isfinite(value).all() or (key != "step" and value.shape != parameter.shape)):
                raise ValueError("invalid optimizer tensor shape or values")
    return manifest
