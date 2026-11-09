"""A frozen, question-balanced SAE scalar shared by attribution and validation."""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.output_dynamics import _atomic_write_text_new, _read_jsonl
from xrl_analysis.sae.data import digest
from xrl_analysis.sae.model_io import hidden, inputs


@dataclass(frozen=True)
class TargetSpec:
    features: tuple[int, ...]
    weights: tuple[float, ...] = ()
    split: str = "discovery"
    segments: tuple[str, ...] = ("reasoning", "response")
    mode: str = "hard"

    def __post_init__(self):
        if not self.features or len(set(self.features)) != len(self.features) or any(type(f) is not int or f < 0 for f in self.features):
            raise ValueError("choose nonempty unique feature IDs")
        if self.weights and (len(self.weights) != len(self.features) or not all(math.isfinite(w) for w in self.weights) or not any(self.weights)):
            raise ValueError("feature weights must be finite, nonzero and aligned")
        if self.split not in ("validation", "discovery", "confirmation") or self.mode not in ("hard", "preactivation"):
            raise ValueError("invalid frozen target split or mode")
        if not self.segments or len(set(self.segments)) != len(self.segments):
            raise ValueError("choose unique token segments")


def parameters(model, prefixes=()):
    named = {n: p for n, p in model.named_parameters() if p.requires_grad and
             (not prefixes or any(n == prefix or n.startswith(prefix + ".") for prefix in prefixes))}
    if not named or any(not any(n == prefix or n.startswith(prefix + ".") for n in named) for prefix in prefixes):
        raise ValueError("parameter scope is empty or contains unmatched prefixes")
    return named


def dot(left, right):
    if left.keys() != right.keys():
        raise ValueError("parameter vector names differ")
    return sum(float((left[n].double().cpu() * right[n].double().cpu()).sum()) for n in left)


def save_gradient(path, baseline, gradient, metadata):
    """Persist a computed target gradient with a verifiable hash sidecar.

    Sharded scoring reuses this exact vector instead of recomputing it per
    shard, so every shard consumes the same frozen gradient. Refuses overwrite.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"gradient file exists: {path}")
    payload = {name: tensor.detach().cpu().clone() for name, tensor in gradient.items()}
    if not payload or any(not torch.isfinite(t).all() for t in payload.values()):
        raise ValueError("gradient is empty or nonfinite")
    torch.save(payload, path)
    manifest = {"schema_version": 1, **metadata, "baseline": float(baseline),
                "parameter_names": list(payload), "gradient_sha256": digest(path)}
    sidecar = path.with_suffix(path.suffix + ".manifest.jsonl")
    _atomic_write_text_new(sidecar, json.dumps(manifest) + "\n")
    return manifest


def load_gradient(path, named):
    """Reload a frozen gradient, verifying digest, scope and finiteness."""
    path = Path(path)
    manifest = _read_jsonl(path.with_suffix(path.suffix + ".manifest.jsonl"))[0]
    if digest(path) != manifest["gradient_sha256"]:
        raise ValueError("frozen gradient file digest differs from its manifest")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if set(payload) != set(named) or any(payload[n].shape != p.shape for n, p in named.items()):
        raise ValueError("frozen gradient parameter scope differs from this model")
    if any(not torch.isfinite(t).all() for t in payload.values()):
        raise ValueError("frozen gradient is nonfinite")
    return manifest, payload


def add_gradients(destination, values, named):
    for (name, _), value in zip(named.items(), values):
        if value is not None:
            if not torch.isfinite(value).all():
                raise ValueError(f"nonfinite gradient in {name}")
            destination[name].add_(value.detach().float().cpu())


class FeatureTarget:
    def __init__(self, dictionary, records, spec):
        self.dictionary, self.spec = dictionary, spec
        if max(spec.features) >= dictionary.W_dec.shape[0]:
            raise ValueError("target feature outside dictionary")
        if {r["bank_id"] for r in records} != {dictionary.metadata["bank_id"]}:
            raise ValueError("target bank and dictionary disagree")
        self.rows = []
        for row in records:
            if row["split"] == spec.split:
                positions = [p for p, s in zip(row["activation_positions"], row["activation_segments"]) if s in spec.segments]
                if positions:
                    self.rows.append((row, positions))
        if not self.rows:
            raise ValueError("no frozen positions for target")
        self.counts = Counter(row["sample_id"] for row, _ in self.rows)
        definition = {"schema_version": 1, "dictionary_id": dictionary.metadata["dictionary_id"],
                      "bank_id": dictionary.metadata["bank_id"], "hook": dictionary.metadata["hook"],
                      "spec": asdict(spec), "aggregation": "positions/response, responses/question, questions",
                      "positions": [{"response_id": r["response_id"], "positions": p} for r, p in self.rows]}
        definition["target_id"] = canonical_fingerprint(definition)
        self.definition = definition

    def terms(self, model, max_length=8192):
        model.eval()
        device = next(model.parameters()).device
        module = model.get_submodule(self.definition["hook"])
        weights = torch.tensor(self.spec.weights or [1.] * len(self.spec.features), device=device)
        for row, positions in self.rows:
            captured = []

            def hook(_module, _args, output, captured=captured, positions=positions):
                captured.append(hidden(output)[0, positions].float())

            handle = module.register_forward_hook(hook)
            try:
                getattr(model, "base_model", model)(**inputs(row, device, max_length))
            finally:
                handle.remove()
            if len(captured) != 1:
                raise ValueError("target hook must run once")
            h = captured[0]
            d = self.dictionary
            pre = ((h - d.center) / d.scale - d.b_dec) @ d.W_enc[:, list(self.spec.features)] + d.b_enc[list(self.spec.features)]
            hard = torch.relu(pre) * (torch.relu(pre) > d.threshold)
            values = hard if self.spec.mode == "hard" else pre
            coefficient = 1. / len(self.counts) / self.counts[row["sample_id"]]
            scalar = (values * weights).sum(-1).mean() * coefficient
            yield scalar, hard, coefficient

    def value(self, model, max_length=8192):
        total, hard, firing = 0., 0., 0.
        with torch.no_grad():
            for term, z, weight in self.terms(model, max_length):
                total += float(term)
                hard += float(z.mean()) * weight
                firing += float((z > 0).float().mean()) * weight
        if not all(math.isfinite(v) for v in (total, hard, firing)):
            raise ValueError("nonfinite target")
        return {"value": total, "hard_mean_activation": hard, "firing_rate": firing}

    def gradient(self, model, named, max_length=8192):
        result = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named.items()}
        total = 0.
        for term, _, _ in self.terms(model, max_length):
            values = torch.autograd.grad(term, tuple(named.values()), allow_unused=True)
            add_gradients(result, values, named)
            total += float(term.detach())
        return total, result


def check_target(model, target, named, *, epsilons=(1e-2, 3e-3), seed=0, max_length=8192):
    """Central differences on a random direction and the normalized target gradient."""
    if not epsilons or any(not math.isfinite(e) or e <= 0 for e in epsilons):
        raise ValueError("finite positive finite-difference epsilons required")
    baseline, gradient = target.gradient(model, named, max_length)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    random = {n: torch.randn(p.shape, generator=generator) for n, p in named.items()}
    original = {n: p.detach().cpu().clone() for n, p in named.items()}
    rows = []
    try:
        for kind, direction in (("random", random), ("gradient", gradient)):
            norm = math.sqrt(dot(direction, direction))
            if norm == 0:
                rows.append({"direction": kind, "unresolved": "zero direction"})
                continue
            direction = {n: d / norm for n, d in direction.items()}
            expected = dot(gradient, direction)
            for epsilon in epsilons:
                observations, masks, effective = [], [], []
                for sign in (-1., 1.):
                    with torch.no_grad():
                        for n, p in named.items():
                            p.copy_((original[n].float() + sign * epsilon * direction[n]).to(p))
                        observations.append(target.value(model, max_length)["value"])
                        masks.append(torch.cat([(z > 0).detach().cpu().flatten() for _, z, _ in target.terms(model, max_length)]))
                        effective.append(math.sqrt(sum(float((p.detach().float().cpu() - original[n].float()).double().square().sum()) for n, p in named.items())))
                measured = (observations[1] - observations[0]) / (2 * epsilon)
                rows.append({"direction": kind, "epsilon": epsilon, "autograd": expected,
                             "finite_difference": measured, "absolute_error": abs(measured - expected),
                             "relative_error": abs(measured - expected) / max(abs(measured), abs(expected), 1e-12),
                             "threshold_crossing_rate": float((masks[0] != masks[1]).float().mean()),
                             "effective_displacement_norms": effective})
    finally:
        with torch.no_grad():
            for n, p in named.items():
                p.copy_(original[n].to(p))
    return {"target": target.definition, "baseline": baseline, "parameter_names": list(named),
            "gradient_norm": math.sqrt(dot(gradient, gradient)), "checks": rows,
            "gate": "unassessed; freeze tolerances on validation, never auto-pass zero gradients"}
