"""PG-only local learning-dynamics example, with an identity preconditioner.

Each source is one complete G8 occurrence. Its clipped GRPO objective is the
mean over all *active tokens in that group*, independent of historical actor
microbatches. ``S`` is the norm of that objective's true logit gradient. For a
fixed probe mean log probability ``Y``, the signed first-order effect is
``-learning_rate * gradient_dot(grad_Y, grad_loss)``.

These routines neither load models nor persist data. They operate on a caller's
single-device, full-parameter FP32 causal LM and keep returned gradients on CPU.
SGD checks have no momentum, weight decay, clipping of parameter gradients, or
optimizer state. Model modes, requires-grad flags and existing .grad values are
preserved; temporary parameter updates are restored even if a forward fails.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from numbers import Real

import torch

from xrl_analysis.mechanisms.contracts import LossContract
from xrl_analysis.mechanisms.objective import token_terms
from xrl_analysis.sae.model_io import inputs


PG_CONTRACT = LossContract(
    group_size=8, temperature=1.0, clip_low=0.2, clip_high=0.2,
    dual_clip=3.0, kl_coefficient=0.0, entropy_coefficient=0.0,
    loss_aggregation="token-mean", accumulation="global-tokens",
)
_CHUNK = 1_048_576


def _finite(value, name):
    if not torch.isfinite(value).all():
        raise ValueError(f"nonfinite {name}")


@contextmanager
def _model_scope(model, *, differentiate):
    named = dict(model.named_parameters())
    if not named:
        raise ValueError("model has no parameters")
    if any(p.dtype != torch.float32 for p in named.values()):
        raise ValueError("minimal transfer requires full-parameter float32 weights")
    if len({p.device for p in named.values()}) != 1:
        raise ValueError("minimal transfer requires a single-device model")
    for name, parameter in named.items():
        _finite(parameter, f"parameter {name}")
    flags = [(p, p.requires_grad) for p in named.values()]
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        if differentiate:
            for p in named.values():
                p.requires_grad_(True)
        with torch.enable_grad() if differentiate else torch.no_grad():
            yield named
    finally:
        for p, enabled in flags:
            p.requires_grad_(enabled)
        for module, training in modes:
            module.training = training


def _validate_row(row, max_length):
    if type(max_length) is not int or max_length < 2:
        raise ValueError("max_length must be an integer >= 2")
    ids, start = row.get("input_ids"), row.get("response_start")
    if (not isinstance(ids, list) or not ids or
            any(type(i) is not int or i < 0 for i in ids)):
        raise ValueError("input_ids must be nonnegative integer tokens")
    if type(start) is not int or not 1 <= start < len(ids):
        raise ValueError("response_start must leave a nonempty prompt and response")
    if len(ids) > max_length:
        raise ValueError("sequence exceeds max_length; never truncate the LM history")
    if row.get("attention_mask", [1] * len(ids)) != [1] * len(ids):
        raise ValueError("expected an unpadded, full-context sequence")
    return start, len(ids) - start


def _frozen_vector(row, field, length):
    values = row.get(field)
    if (not isinstance(values, list) or len(values) != length or
            any(not isinstance(v, Real) or not math.isfinite(v) for v in values)):
        raise ValueError(f"{field} needs one finite value per response token")
    return values


def _logits(model, row, max_length):
    device = next(model.parameters()).device
    identified = {"response_id": row.get("trajectory_id", "unnamed-response"), **row}
    scores = model(**inputs(identified, device, max_length)).logits
    if scores.ndim != 3 or scores.shape[0] != 1 or scores.shape[1] != len(row["input_ids"]):
        raise ValueError("model must return full-context logits [1, tokens, vocabulary]")
    if scores.dtype != torch.float32:
        raise ValueError("minimal transfer requires FP32 logits; disable autocast")
    _finite(scores, "logits")
    if max(row["input_ids"]) >= scores.shape[-1]:
        raise ValueError("input token lies outside the model vocabulary")
    return scores


def _empty_gradient(named):
    return {name: torch.zeros_like(p, device="cpu") for name, p in named.items()}


def _accumulate_gradient(destination, scalar, named):
    if not scalar.requires_grad:
        return
    values = torch.autograd.grad(scalar, tuple(named.values()), allow_unused=True)
    for (name, _), value in zip(named.items(), values):
        if value is not None:
            _finite(value, f"gradient {name}")
            destination[name].add_(value.detach().cpu())
            _finite(destination[name], f"accumulated gradient {name}")


def _validate_pair(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("gradient parameter names differ or are empty")
    for name, a in left.items():
        b = right[name]
        if (not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor) or
                a.shape != b.shape or not a.is_floating_point() or not b.is_floating_point()):
            raise ValueError(f"incompatible gradient tensor {name}")
        _finite(a, f"left gradient {name}")
        _finite(b, f"right gradient {name}")


def gradient_dot(a, b):
    """Double-precision inner product with bounded temporary CPU storage."""
    _validate_pair(a, b)
    total = 0.0
    for name, left in a.items():
        left, right = left.detach().reshape(-1), b[name].detach().reshape(-1)
        for offset in range(0, left.numel(), _CHUNK):
            x = left[offset:offset + _CHUNK].to(device="cpu", dtype=torch.float64)
            y = right[offset:offset + _CHUNK].to(device="cpu", dtype=torch.float64)
            total += float(torch.dot(x, y))
    if not math.isfinite(total):
        raise ValueError("nonfinite gradient inner product")
    return total


def group_signal_gradient(model, rows, *, max_length=8192):
    """Return ``(stats, dL/dtheta)`` for one complete, frozen G8 source.

    Required response arrays are ``response_mask``, ``old_log_probs``, and
    ``advantages``. They retain the full response, including masked positions.
    The caller validates corpus identity/reward contracts when loading its bank.
    The clipping derivative, dual clip and log-ratio clamp all come from the
    same PyTorch expression used by the repository's GRPO replay objective.
    """
    rows = list(rows)
    if len(rows) != PG_CONTRACT.group_size:
        raise ValueError("source must be one complete G8 group; never drop responses")
    total_tokens = 0
    all_zero_advantages = True
    for row in rows:
        start, length = _validate_row(row, max_length)
        mask = _frozen_vector(row, "response_mask", length)
        if any(v not in (0, 1) for v in mask) or not any(mask):
            raise ValueError("response_mask must be nonempty and binary")
        old = _frozen_vector(row, "old_log_probs", length)
        if any(v > 1e-5 for v in old):
            raise ValueError("old_log_probs must not be positive")
        advantages = _frozen_vector(row, "advantages", length)
        all_zero_advantages = all_zero_advantages and all(
            advantage == 0 or not active for advantage, active in zip(advantages, mask)
        )
        total_tokens += int(sum(mask))
    if len({tuple(row["input_ids"][:row["response_start"]]) for row in rows}) != 1:
        raise ValueError("a G8 source must contain exactly one prompt")
    if any("group_id" in row for row in rows) and len({row.get("group_id") for row in rows}) != 1:
        raise ValueError("a G8 source must contain exactly one group_id")

    loss_total, signal_squared, clipped_tokens = 0.0, 0.0, 0
    ratio_min, ratio_max = math.inf, -math.inf
    with _model_scope(model, differentiate=True) as named:
        gradient = _empty_gradient(named)
        if all_zero_advantages:
            # The PG objective and its derivatives vanish identically when
            # every active advantage is zero; no model evaluation is needed.
            return {
                "loss": 0.0, "S": 0.0, "gradient_norm": 0.0,
                "tokens": total_tokens, "responses": len(rows),
                "clipped_token_fraction": 0.0, "ratio_min": None, "ratio_max": None,
                "zero_signal": True, "forward_skipped_zero_advantages": True,
                "normalization": "complete-group-global-token-mean",
                "temperature": 1.0, "objective": "clipped-GRPO-PG-only",
                "preconditioner": "identity",
            }, gradient
        for row in rows:
            start = row["response_start"]
            logits = _logits(model, row, max_length)[0, start - 1:-1]
            device = logits.device
            labels = torch.tensor(row["input_ids"][start:], device=device)
            logp = logits.gather(-1, labels[:, None]).squeeze(-1) - logits.logsumexp(-1)
            old, advantage, mask = (
                torch.tensor(row[key], dtype=torch.float32, device=device)
                for key in ("old_log_probs", "advantages", "response_mask")
            )
            terms, ratio, clipped = token_terms(
                logp, old, logp.detach(), advantage, torch.zeros_like(logp), PG_CONTRACT,
            )
            loss = (terms["task"] * mask).sum() / total_tokens
            _finite(loss, "source loss")
            loss_total += float(loss.detach())
            active = mask.bool()
            ratio_min = min(ratio_min, float(ratio[active].detach().min()))
            ratio_max = max(ratio_max, float(ratio[active].detach().max()))
            clipped_tokens += int((clipped & active).sum())
            if loss.requires_grad:
                signal = torch.autograd.grad(loss, logits, retain_graph=True)[0]
                _finite(signal, "logit gradient")
                norm = float(torch.linalg.vector_norm(signal.detach(), dtype=torch.float64))
                signal_squared += norm * norm
                del signal
                if norm != 0.0:
                    _accumulate_gradient(gradient, loss, named)
            del loss, terms, logp, logits, ratio, clipped, old, advantage, mask, labels, active
    norm = math.sqrt(gradient_dot(gradient, gradient))
    signal_norm = math.sqrt(signal_squared)
    return {
        "loss": loss_total, "S": signal_norm, "gradient_norm": norm,
        "tokens": total_tokens, "responses": len(rows),
        "clipped_token_fraction": clipped_tokens / total_tokens,
        "ratio_min": ratio_min, "ratio_max": ratio_max,
        "zero_signal": signal_norm == 0.0,
        "forward_skipped_zero_advantages": False,
        "normalization": "complete-group-global-token-mean",
        "temperature": 1.0, "objective": "clipped-GRPO-PG-only",
        "preconditioner": "identity",
    }, gradient


def probe_value_gradient(model, row, *, max_length=8192, gradient=True):
    """Mean fixed-target log probability and, optionally, its full gradient.

    ``response_content_target_indices`` are absolute input-token indices: each
    token at index ``i`` is predicted by logits at ``i - 1``. If this field is
    absent, use the entire response. An explicitly empty target is invalid.
    """
    start, _ = _validate_row(row, max_length)
    targets = row.get("response_content_target_indices", list(range(start, len(row["input_ids"]))))
    if (not isinstance(targets, list) or not targets or
            any(type(i) is not int or not start <= i < len(row["input_ids"]) for i in targets) or
            len(set(targets)) != len(targets)):
        raise ValueError("probe targets must be nonempty unique response token indices")
    with _model_scope(model, differentiate=gradient) as named:
        logits = _logits(model, row, max_length)
        device = logits.device
        positions = torch.tensor(targets, dtype=torch.long, device=device)
        labels = torch.tensor(row["input_ids"], dtype=torch.long, device=device)[positions]
        scores = logits[0, positions - 1]
        values = scores.gather(-1, labels[:, None]).squeeze(-1) - scores.logsumexp(-1)
        # FP64 scalar reduction reduces cancellation in the independent SGD
        # forward check; the model and the log-probability arithmetic stay FP32.
        scalar = values.double().mean()
        _finite(scalar, "probe value")
        result = _empty_gradient(named) if gradient else None
        if gradient:
            _accumulate_gradient(result, scalar, named)
        return float(scalar.detach()), result


def measure_sgd_step(model, g, probes, learning_rate, *, max_length=8192, probe_gradients=None):
    """Apply one FP32 SGD step, read probes and restore the exact anchor.

    Optional ``probe_gradients`` follow the same order as ``probes``. Their
    inner products with the *represented* parameter displacement separate
    FP32 update rounding from nonlinear Taylor error. Zeroed-update fraction
    counts nonzero ideal coordinate changes rounded to exactly zero.
    """
    if not isinstance(learning_rate, Real) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    probes = list(probes)
    if not probes:
        raise ValueError("at least one fixed probe is required")
    if probe_gradients is not None:
        probe_gradients = list(probe_gradients)
        if len(probe_gradients) != len(probes):
            raise ValueError("probe gradients must align with the probe order")
    with _model_scope(model, differentiate=False) as named:
        _validate_pair(named, g)
        if probe_gradients is not None:
            for probe_gradient in probe_gradients:
                _validate_pair(named, probe_gradient)
        original = {name: p.detach().cpu().clone() for name, p in named.items()}
        buffers = [(buffer, buffer.detach().cpu().clone()) for buffer in model.buffers()]
        actual_squared = ideal_squared = error_squared = 0.0
        changed_coordinates = zeroed_coordinates = 0
        actual_linear = [0.0] * len(probes) if probe_gradients is not None else None
        try:
            for name, parameter in named.items():
                parameter.add_(g[name].detach().to(parameter), alpha=-float(learning_rate))
                _finite(parameter, f"updated parameter {name}")
                updated = parameter.detach().cpu().reshape(-1)
                anchor = original[name].reshape(-1)
                direction = g[name].detach().reshape(-1)
                for offset in range(0, updated.numel(), _CHUNK):
                    selection = slice(offset, offset + _CHUNK)
                    actual = updated[selection].double() - anchor[selection].double()
                    ideal = -float(learning_rate) * direction[selection].to(device="cpu", dtype=torch.float64)
                    actual_squared += float(torch.dot(actual, actual))
                    ideal_squared += float(torch.dot(ideal, ideal))
                    error = actual - ideal
                    error_squared += float(torch.dot(error, error))
                    nonzero = ideal != 0
                    changed_coordinates += int(nonzero.sum())
                    zeroed_coordinates += int((nonzero & (actual == 0)).sum())
                    if probe_gradients is not None:
                        for index, probe_gradient in enumerate(probe_gradients):
                            vector = probe_gradient[name].detach().reshape(-1)[selection].to(device="cpu", dtype=torch.float64)
                            actual_linear[index] += float(torch.dot(vector, actual))
            values = [probe_value_gradient(model, row, max_length=max_length, gradient=False)[0] for row in probes]
        finally:
            for name, parameter in named.items():
                parameter.copy_(original[name].to(parameter))
            for buffer, anchor in buffers:
                buffer.copy_(anchor.to(buffer))
        actual_norm, ideal_norm, error_norm = map(math.sqrt, (actual_squared, ideal_squared, error_squared))
        if not all(math.isfinite(x) for x in (actual_norm, ideal_norm, error_norm, *(actual_linear or []))):
            raise ValueError("nonfinite SGD displacement diagnostics")
        return {
            "learning_rate": float(learning_rate), "probe_values": values,
            "actual_displacement_norm": actual_norm,
            "ideal_displacement_norm": ideal_norm,
            "displacement_rounding_error_norm": error_norm,
            "displacement_relative_rounding_error": error_norm / ideal_norm if ideal_norm else 0.0,
            "zeroed_update_fraction": zeroed_coordinates / changed_coordinates if changed_coordinates else 0.0,
            "ideal_nonzero_coordinates": changed_coordinates,
            "zeroed_update_coordinates": zeroed_coordinates,
            "actual_linear_changes": actual_linear,
            "anchor_restored": True, "optimizer": "SGD-no-momentum-no-weight-decay",
        }
