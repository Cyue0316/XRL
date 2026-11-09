"""CPU checks of the Chapter 3 single-step example, without model downloads."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from xrl_analysis.minimal_transfer import (
    gradient_dot,
    group_signal_gradient,
    measure_sgd_step,
    probe_value_gradient,
)


class TinyCausalModel(torch.nn.Module):
    """A nonlinear, deterministic language model with no external dependencies."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(7, 4)
        self.output = torch.nn.Linear(4, 7)
        self.register_buffer("position_scale", torch.tensor(0.07))
        with torch.no_grad():
            self.embedding.weight.copy_(torch.sin(torch.arange(28).reshape(7, 4)) * 0.4)
            self.output.weight.copy_(torch.cos(torch.arange(28).reshape(7, 4)) * 0.6)
            self.output.bias.copy_(torch.linspace(-0.4, 0.5, 7))
        self.failure_anchor = None
        self.saw_changed_anchor = False

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        del attention_mask, use_cache
        if self.failure_anchor is not None and any(
            not torch.equal(parameter.detach(), self.failure_anchor[name])
            for name, parameter in self.named_parameters()
        ):
            self.saw_changed_anchor = True
            # Even a buffer changed by a failing forward must be restored.
            self.position_scale.add_(1.0)
            raise RuntimeError("intentional perturbed-probe failure")
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        hidden = torch.tanh(self.embedding(input_ids) + positions[None, :, None] * self.position_scale)
        return SimpleNamespace(logits=self.output(hidden))


def forward_logits(model, row):
    ids = torch.tensor([row["input_ids"]], dtype=torch.long)
    return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits


def source_group(model):
    """Eight complete responses, with active, PPO-clipped and dual-clipped tokens."""
    rows = []
    for index in range(8):
        row = {
            "group_id": "source-group",
            "trajectory_id": f"source-{index}",
            "response_id": f"source-{index}",
            "input_ids": [0, 1, 2, (index + 3) % 7, 4, 6],
            "response_start": 2,
            "response_mask": [1, 1, 1, int(index % 2 == 0)],
            "advantages": [1.0, -1.0, 0.8, -1.0],
            "reward": float(index % 2),
        }
        ratios = torch.tensor([1.7, 0.4, 1.05, 4.0] if index % 2 == 0 else [0.9, 1.4, 1.05, 4.0])
        with torch.no_grad():
            logits = forward_logits(model, row)[0, 1:-1]
            labels = torch.tensor(row["input_ids"][2:])
            logp = logits.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
            row["old_log_probs"] = (logp - ratios.log()).tolist()
        rows.append(row)
    return rows


def fixed_probe():
    return {
        "response_id": "held-out-probe",
        "input_ids": [0, 1, 2, 6, 4, 0],
        "response_start": 2,
        # Exclude a special token and the final EOS; these are absolute indices.
        "response_content_target_indices": [2, 4],
    }


def independent_pg_autograd(model, rows):
    """Build the scalar objective directly; do not reuse the implementation helpers."""
    denominator = sum(sum(row["response_mask"]) for row in rows)
    logit_nodes, losses, naive_signals = [], [], []
    for row in rows:
        logits = forward_logits(model, row)[0, row["response_start"] - 1 : -1]
        labels = torch.tensor(row["input_ids"][row["response_start"] :])
        logp = torch.log_softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)
        advantage = torch.tensor(row["advantages"])
        mask = torch.tensor(row["response_mask"])
        ratio = torch.exp(torch.clamp(logp - torch.tensor(row["old_log_probs"]), -20, 20))
        ordinary = -advantage * ratio
        bounded = -advantage * torch.clamp(ratio, 0.8, 1.2)
        policy = torch.maximum(ordinary, bounded)
        policy = torch.where(advantage < 0, torch.minimum(-3.0 * advantage, policy), policy)
        losses.append((policy * mask).sum() / denominator)
        logit_nodes.append(logits)
        onehot = torch.nn.functional.one_hot(labels, logits.shape[-1])
        naive_signals.append(
            (-advantage * ratio * mask / denominator)[:, None] * (onehot - logits.softmax(-1))
        )
    loss = torch.stack(losses).sum()
    named = dict(model.named_parameters())
    derivatives = torch.autograd.grad(loss, tuple(logit_nodes) + tuple(named.values()))
    signals, gradients = derivatives[: len(rows)], derivatives[len(rows) :]
    signal_norm = torch.cat([value.detach().reshape(-1).double() for value in signals]).norm().item()
    naive_norm = torch.cat([value.detach().reshape(-1).double() for value in naive_signals]).norm().item()
    return float(loss.detach()), signal_norm, dict(zip(named, gradients)), signals, naive_norm


def assert_state_equal(model, parameters, buffers, modes, requires_grad, previous_gradients):
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter.detach(), parameters[name]), name
        assert parameter.requires_grad == requires_grad[name], name
        if previous_gradients[name] is None:
            assert parameter.grad is None
        else:
            assert torch.equal(parameter.grad, previous_gradients[name]), name
    for name, value in model.named_buffers():
        assert torch.equal(value, buffers[name]), name
    assert {name: module.training for name, module in model.named_modules()} == modes


def saved_state(model):
    return (
        {name: value.detach().clone() for name, value in model.named_parameters()},
        {name: value.detach().clone() for name, value in model.named_buffers()},
        {name: module.training for name, module in model.named_modules()},
        {name: value.requires_grad for name, value in model.named_parameters()},
        {name: None if value.grad is None else value.grad.clone() for name, value in model.named_parameters()},
    )


def test_clipped_pg_signal_and_gradient_match_independent_autograd():
    model = TinyCausalModel()
    rows = source_group(model)
    expected_loss, expected_signal, expected_gradient, signals, naive_signal = independent_pg_autograd(model, rows)
    stats, gradient = group_signal_gradient(model, rows)

    assert stats["loss"] == pytest.approx(expected_loss, abs=2e-7)
    assert stats["S"] == pytest.approx(expected_signal, rel=2e-6, abs=1e-8)
    assert stats["tokens"] == 28
    assert stats["responses"] == 8
    for name in expected_gradient:
        torch.testing.assert_close(gradient[name], expected_gradient[name], rtol=2e-6, atol=2e-8)
        assert gradient[name].device.type == "cpu"
    # The first two tokens are PPO-clipped; the last is dual-clipped.
    assert torch.count_nonzero(signals[0][[0, 1, 3]]) == 0
    assert torch.count_nonzero(signals[0][2]) > 0
    assert naive_signal > expected_signal * 2


def test_equal_rewards_with_zero_advantages_produce_no_pg_update():
    model = TinyCausalModel()
    rows = source_group(model)
    for row in rows:
        row["reward"] = 0.0
        row["advantages"] = [0.0] * 4
    with patch.object(model, "forward", side_effect=AssertionError("zero signal must skip every forward")) as forward:
        stats, gradient = group_signal_gradient(model, rows)
        forward.assert_not_called()
    assert stats["forward_skipped_zero_advantages"] is True
    assert stats["ratio_min"] is None and stats["ratio_max"] is None
    assert stats["S"] == 0.0
    assert stats["loss"] == 0.0
    assert stats["gradient_norm"] == 0.0
    assert all(torch.count_nonzero(value) == 0 for value in gradient.values())
    baseline, _ = probe_value_gradient(model, fixed_probe(), gradient=False)
    result = measure_sgd_step(model, gradient, [fixed_probe()], learning_rate=0.1)
    assert result["probe_values"] == [baseline]
    assert result["actual_displacement_norm"] == 0.0


def test_probe_is_mean_of_shifted_content_targets_and_its_gradient():
    model = TinyCausalModel()
    probe = fixed_probe()
    logits = forward_logits(model, probe)[0]
    positions = torch.tensor(probe["response_content_target_indices"])
    labels = torch.tensor(probe["input_ids"])[positions]
    expected = logits[positions - 1].log_softmax(-1).gather(1, labels[:, None]).mean()
    named = dict(model.named_parameters())
    derivatives = torch.autograd.grad(expected, tuple(named.values()))

    value, gradient = probe_value_gradient(model, probe)
    assert value == pytest.approx(float(expected.detach()), abs=2e-7)
    for name, derivative in zip(named, derivatives):
        torch.testing.assert_close(gradient[name], derivative, rtol=1e-6, atol=1e-7)
    value_only, absent_gradient = probe_value_gradient(model, probe, gradient=False)
    assert value_only == value
    assert absent_gradient is None

    whole_response = deepcopy(probe)
    whole_response.pop("response_content_target_indices")
    whole_value, _ = probe_value_gradient(model, whole_response, gradient=False)
    assert abs(whole_value - value) > 0.01


def test_full_parameter_gradients_restore_frozen_flags_and_existing_gradients():
    model = TinyCausalModel()
    rows = source_group(model)
    _, reference = group_signal_gradient(model, rows)
    model.train()
    model.embedding.eval()
    model.output.bias.requires_grad_(False)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.37)
    state = saved_state(model)

    _, measured = group_signal_gradient(model, rows)
    assert torch.count_nonzero(measured["output.bias"]) > 0
    for name in reference:
        assert torch.equal(measured[name], reference[name])
    assert_state_equal(model, *state)
    probe_value_gradient(model, fixed_probe())
    assert_state_equal(model, *state)


def test_sgd_restores_parameters_bitwise_and_model_state_between_steps():
    model = TinyCausalModel()
    model.train()
    model.embedding.eval()
    model.output.bias.requires_grad_(False)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, -0.29)
    state = saved_state(model)
    gradient = {name: torch.full_like(value, 0.1234567) for name, value in model.named_parameters()}
    probe = fixed_probe()

    first = measure_sgd_step(model, gradient, [probe], learning_rate=0.13)
    assert first["actual_displacement_norm"] > 0
    assert_state_equal(model, *state)
    second = measure_sgd_step(model, gradient, [probe], learning_rate=0.13)
    assert second["probe_values"] == first["probe_values"]
    assert_state_equal(model, *state)


def test_sgd_restores_anchor_and_buffers_after_perturbed_forward_raises():
    model = TinyCausalModel()
    model.train()
    model.embedding.eval()
    model.output.bias.requires_grad_(False)
    state = saved_state(model)
    model.failure_anchor = state[0]
    gradient = {name: torch.full_like(value, 0.1234567) for name, value in model.named_parameters()}

    with pytest.raises(RuntimeError, match="intentional perturbed-probe failure"):
        measure_sgd_step(model, gradient, [fixed_probe()], learning_rate=0.13)
    assert model.saw_changed_anchor
    assert_state_equal(model, *state)


def test_finite_sgd_residual_decreases_quadratically_when_step_is_halved():
    model = TinyCausalModel()
    probe = fixed_probe()
    baseline, gradient = probe_value_gradient(model, probe)
    independent_squared_norm = sum(float(value.double().square().sum()) for value in gradient.values())
    assert gradient_dot(gradient, gradient) == pytest.approx(independent_squared_norm, rel=1e-12)
    state = saved_state(model)
    residuals = []
    for eta in (0.05, 0.025):
        result = measure_sgd_step(model, gradient, [probe], learning_rate=eta, probe_gradients=[gradient])
        prediction = -eta * independent_squared_norm
        actual = result["probe_values"][0] - baseline
        residuals.append(abs(actual - prediction))
        assert actual < 0
        assert abs(actual - prediction) / abs(prediction) < 0.04
        assert result["actual_linear_changes"][0] == pytest.approx(prediction, abs=2e-7)
        assert result["ideal_displacement_norm"] == pytest.approx(eta * independent_squared_norm ** 0.5, rel=1e-6)
        assert_state_equal(model, *state)
    assert residuals[0] > 2e-6  # Ensure the check resolves curvature above fp32 noise.
    assert 0.19 < residuals[1] / residuals[0] < 0.31


@pytest.mark.parametrize("invalid", ["incomplete-group", "too-long", "empty-content"])
def test_invalid_experiment_inputs_fail_without_truncation(invalid):
    model = TinyCausalModel()
    rows = source_group(model)
    with pytest.raises(ValueError):
        if invalid == "incomplete-group":
            group_signal_gradient(model, rows[:-1])
        elif invalid == "too-long":
            group_signal_gradient(model, rows, max_length=5)
        else:
            probe = fixed_probe()
            probe["response_content_target_indices"] = []
            probe_value_gradient(model, probe)
