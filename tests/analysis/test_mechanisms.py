from __future__ import annotations

import ast
import copy
import json
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from xrl_analysis.mechanisms.__main__ import main
from xrl_analysis.mechanisms.contracts import LossContract, group_advantages, load_groups, save_groups, validate_groups
from xrl_analysis.mechanisms.influence import conjugate_gradient, curvature_target, loss_gradient, score_groups, select_controls
from xrl_analysis.mechanisms.objective import row_coefficients, token_statistics, token_terms
from xrl_analysis.mechanisms.readout import feature_cards, lens_directions, output_link, pathway_report
from xrl_analysis.mechanisms.rollout import SamplingSpec, generate_tokens, sample_group
from xrl_analysis.mechanisms.runner import run_branch
from xrl_analysis.mechanisms.targets import FeatureTarget, TargetSpec, check_target, dot, load_gradient, parameters, save_gradient
from xrl_analysis.mechanisms.updates import Anchor, OptimizerSpec, calibrate, load_optimizer, marginal, save_optimizer, update
from xrl_analysis.output_dynamics import _write_jsonl_new
from xrl_analysis.sae.data import ActivationCache, freeze_bank, write_json
from xrl_analysis.sae.dictionary import FrozenDictionary, save_dictionary
from xrl_analysis.sae.model_io import extract, intervene, model_fingerprint


@pytest.fixture(autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(8)
    config = Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                        eos_token_id=31, pad_token_id=0, bos_token_id=1)
    config._attn_implementation = "eager"
    return Qwen2ForCausalLM(config).float().eval()


def bank_fixture():
    raw, assignments = [], []
    for i, split in enumerate(("fit", "validation", "discovery", "discovery", "confirmation")):
        sample = f"q{i}"
        assignments.append({"sample_id": sample, "family_id": sample, "split": split})
        for j in range(1 if i % 2 else 2):
            raw.append({"sample_id": sample, "response_id": f"{sample}-{j}", "tokenizer_id": "tiny",
                        "difficulty_initial": "frontier-hard", "input_ids": [i + 1, 9, 12 + j, 14, 15],
                        "response_start": 2, "source_score": j})
    return freeze_bank(raw, assignments, max_positions=4)


def dictionary_fixture(rows):
    state = {"W_enc": torch.eye(8), "W_dec": torch.eye(8), "b_enc": torch.ones(8),
             "b_dec": torch.zeros(8), "threshold": torch.tensor(.01)}
    return FrozenDictionary(state, np.zeros(8), 2., {"bank_id": rows[0]["bank_id"], "hook": "model.layers.0", "dictionary_id": "fixture"})


def target_fixture():
    rows, _ = bank_fixture()
    dictionary = dictionary_fixture(rows)
    return FeatureTarget(dictionary, rows, TargetSpec((0, 1), (1., -.5)))


def group_fixture(model, contract, *, group_id="g0", phase="screening", seed=5, actor_id="fixture"):
    rows = []
    rewards = [float(i % 2) for i in range(contract.group_size)]
    advantages = group_advantages(rewards, contract)
    for i, adv in enumerate(advantages):
        ids = [20, 21] + [10 + i % 4, 13, 14][:1 + i % 3]
        row = {"sample_id": "train", "family_id": "train-family", "group_id": group_id, "trajectory_id": f"{group_id}:{i}",
               "response_id": f"{group_id}:{i}", "tokenizer_id": "tiny", "actor_id": actor_id, "reference_id": "base",
               "phase": phase, "rollout_seed": seed, "difficulty_initial": "frontier-hard", "input_ids": ids,
               "response_start": 2, "reward": rewards[i], "response_mask": [1] * (len(ids) - 2),
               "advantages": [float(adv)] * (len(ids) - 2)}
        with torch.no_grad():
            row["old_log_probs"] = token_statistics(model, row, contract.temperature)[0].tolist()
        row["ref_log_probs"] = [v - .2 for v in row["old_log_probs"]]
        rows.append(row)
    return rows


def repository_objective():
    """Execute ONLY named definitions from fixed, trusted repository source.

    Avoid importing verl's unrelated Ray/packaging runtime in the analysis env.
    The oracle remains the actual current actor source, not a copied formula.
    """
    root = Path(__file__).resolve().parents[2]
    functions = {"compute_policy_loss", "agg_loss", "kl_penalty", "compute_grpo_outcome_advantage"}
    module = ast.parse((root / "verl/trainer/ppo/core_algos.py").read_text())
    nodes = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name in functions]
    for node in nodes:
        node.decorator_list = []
    functional = ast.parse((root / "verl/utils/torch_functional.py").read_text())
    means = [n for n in functional.body if isinstance(n, ast.FunctionDef) and n.name == "masked_mean"]
    namespace = {"torch": torch, "np": np, "defaultdict": defaultdict}
    exec(compile(ast.Module(body=means, type_ignores=[]), "trusted-masked-mean", "exec"), namespace)
    namespace["verl_F"] = SimpleNamespace(masked_mean=namespace["masked_mean"])
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "trusted-verl-objective", "exec"), namespace)
    return namespace


@pytest.mark.parametrize("kl_type", ["kl", "abs", "mse", "low_var_kl"])
def test_policy_kl_advantage_and_gradient_match_actual_verl(kl_type):
    reference = repository_objective()
    c = LossContract(group_size=4, kl_type=kl_type)
    old = torch.tensor([[-1., -2., -3., -2.]])
    current = (old + torch.tensor([[-.8, .9, 2., -3.]])).requires_grad_()
    adv = torch.tensor([[1., 1., -1., -1.]])
    mask = torch.tensor([[1., 0., 1., 1.]])
    terms, _, _ = token_terms(current, old, old - .1, adv, current * 0, c)
    expected = reference["compute_policy_loss"](old, current, adv, mask, cliprange=.2)[0]
    observed = (terms["task"] * mask).sum() / mask.sum()
    assert torch.allclose(expected, observed)
    assert torch.allclose(torch.autograd.grad(expected, current, retain_graph=True)[0],
                          torch.autograd.grad(observed, current, retain_graph=True)[0])
    assert torch.allclose(terms["kl"] / c.kl_coefficient, reference["kl_penalty"](current, old - .1, kl_type))
    rewards = torch.tensor([[0.], [1.], [1.], [0.]])
    expected, _ = reference["compute_grpo_outcome_advantage"](rewards, torch.ones(4, 1), np.zeros(4))
    assert torch.allclose(group_advantages([0., 1., 1., 0.], c), expected[:, 0])
    assert torch.equal(group_advantages([1.] * 4, c), torch.zeros(4))


def test_contract_incomplete_group_leakage_corruption_and_occurrences(tmp_path):
    model, c = tiny_model(), LossContract(group_size=4)
    rows = group_fixture(model, c)
    bank, _ = bank_fixture()
    assert len(validate_groups(rows, c, bank=bank)) == 1
    with pytest.raises(ValueError, match="incomplete"):
        validate_groups(rows[:-1], c)
    wrong = copy.deepcopy(rows)
    wrong[0]["advantages"][0] += 1
    with pytest.raises(ValueError, match="advantages"):
        validate_groups(wrong, c)
    wrong = copy.deepcopy(rows)
    wrong[0]["family_id"] = bank[0]["family_id"]
    with pytest.raises(ValueError, match="overlaps"):
        validate_groups(wrong, c, bank=bank)
    repeated = rows + group_fixture(model, c, group_id="next", seed=7)
    assert len(validate_groups(repeated, c)) == 2
    save_groups(tmp_path / "groups", repeated, c, {"test": True})
    assert len(load_groups(tmp_path / "groups")[0]) == 2
    with (tmp_path / "groups/groups.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="modified"):
        load_groups(tmp_path / "groups")


@pytest.mark.parametrize("micro_size", [1, 2, 4])
@pytest.mark.parametrize("aggregation", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum"])
def test_accumulation_matches_padded_actor_microbatches(micro_size, aggregation):
    c = LossContract(group_size=4, micro_batch_size=micro_size, loss_aggregation=aggregation)
    rows = [{"response_mask": [1.] * n} for n in (1, 2, 3, 4)]
    losses_ = [torch.arange(n, dtype=torch.float32) + i + 1 for i, n in enumerate((1, 2, 3, 4))]
    observed = sum(v.sum() * w for v, w in zip(losses_, row_coefficients(rows, c)))
    reference = repository_objective()
    expected = 0.
    for start in range(0, 4, micro_size):
        padded, mask = torch.zeros(micro_size, 4), torch.zeros(micro_size, 4)
        for i, vector in enumerate(losses_[start:start + micro_size]):
            padded[i, :len(vector)] = vector
            mask[i, :len(vector)] = 1
        expected += reference["agg_loss"](padded, mask, aggregation) / (4 / micro_size)
    assert torch.allclose(observed, expected)
    assert row_coefficients(rows, replace(c, accumulation="global-tokens", loss_aggregation="token-mean")) == [.1] * 4


def test_target_gradient_fd_scope_rollback_and_question_balance():
    model, target = tiny_model(), target_fixture()
    named = parameters(model)
    baseline = copy.deepcopy(model.state_dict())
    report = check_target(model, target, named, epsilons=(.02, .01))
    assert report["gradient_norm"] > 0
    assert max(r["absolute_error"] for r in report["checks"]) < 1e-4
    assert all(torch.equal(v, model.state_dict()[n]) for n, v in baseline.items())
    _, gradients = target.gradient(model, named)
    assert gradients["lm_head.weight"].eq(0).all()
    assert gradients["model.embed_tokens.weight"].norm() > 0
    assert not model.model.layers[0]._forward_hooks
    coefficients = list(term[2] for term in target.terms(model))
    assert sorted(coefficients) == [.25, .25, .5]


def test_frozen_gradient_reuse_matches_direct_score(tmp_path):
    model, target, c = tiny_model(), target_fixture(), LossContract(group_size=4)
    named = parameters(model)
    groups = {"first": group_fixture(model, c), "second": group_fixture(model, c, group_id="g1", seed=6)}
    direct = score_groups(model, named, groups, c, target, learning_rate=1e-3)
    baseline, gradient = target.gradient(model, named)
    path = tmp_path / "grad.pt"
    manifest = save_gradient(path, baseline, gradient, {"model_fingerprint": "fixture", "target_id": target.definition["target_id"]})
    assert path.exists() and manifest["baseline"] == baseline
    with pytest.raises(FileExistsError):
        save_gradient(path, baseline, gradient, {"model_id": "again"})
    loaded_manifest, loaded = load_gradient(path, named)
    assert loaded_manifest["gradient_sha256"] == manifest["gradient_sha256"]
    assert all(torch.equal(loaded[n], gradient[n]) for n in named)
    reused = score_groups(model, named, groups, c, target, learning_rate=1e-3,
                          precomputed_gradient=(loaded_manifest["baseline"], loaded))
    assert reused == direct  # bit-identical: same gradient vector, same determinism
    with pytest.raises(ValueError):
        load_gradient(path, {n: p for n, p in named.items() if n != next(iter(named))})


def test_zero_entropy_component_is_exact_zero_skipped_backward():
    model, target, c = tiny_model(), target_fixture(), LossContract(group_size=4, entropy_coefficient=0.)
    named = parameters(model)
    rows = group_fixture(model, c)
    value, gradient = loss_gradient(model, named, rows, c, "entropy")
    assert value == 0. and all(not g.any() and g.dtype == torch.float32 for g in gradient.values())
    report = score_groups(model, named, {"g0": rows}, c, target, learning_rate=1e-3)
    entropy = report["group_records"][0]["components"]["entropy"]
    assert entropy["loss"] == 0. and entropy["local_sgd"] == 0. and entropy["gradient_norm"] == 0.
    assert entropy["negative_cosine"] is None  # zero vector; no fabricated direction
    active = LossContract(group_size=4, entropy_coefficient=.1)
    rows_active = group_fixture(model, active)
    value_active, gradient_active = loss_gradient(model, named, rows_active, active, "entropy")
    assert value_active > 0. or any(g.any() for g in gradient_active.values())  # real term still computed


def test_local_score_predicts_sgd_and_adam_calibration_resets_state():
    model, target, c = tiny_model(), target_fixture(), LossContract(group_size=4, kl_coefficient=0.)
    groups = {"first": group_fixture(model, c), "second": group_fixture(model, c, group_id="g1", seed=6)}
    named = parameters(model)
    spec = OptimizerSpec(kind="sgd", lr=1e-3, weight_decay=0., grad_clip=100.)
    scores = score_groups(model, named, groups, c, target, learning_rate=spec.lr)
    report = calibrate(model, spec.build(named), named, groups, c, spec, target)
    for score, actual in zip(scores["group_records"], report["records"]):
        expected = score["components"]["total"]["local_sgd"]
        assert actual["branches"]["total"]["predicted"] == pytest.approx(expected, abs=1e-7)
        assert actual["branches"]["total"]["observed"] == pytest.approx(expected, rel=.1, abs=1e-6)
        assert actual["branches"]["task_zero"]["update_norm"] == 0
    adam_spec = OptimizerSpec(lr=1e-4, weight_decay=0.)
    optimizer = adam_spec.build(named)
    update(model, optimizer, named, groups["first"], c, adam_spec)
    anchor = Anchor(model, optimizer)
    report = calibrate(model, optimizer, named, groups, c, adam_spec, target)
    assert report["records"][0]["branches"]["task_zero"]["update_norm"] > 0  # momentum persists
    assert all(torch.equal(v, model.state_dict()[n]) for n, v in anchor.model.items())
    assert all(int(s["step"]) == 1 for s in optimizer.state.values())


def test_safe_optimizer_continuation_and_marginal_restore(tmp_path):
    model, c, target = tiny_model(), LossContract(group_size=4), target_fixture()
    named, spec = parameters(model), OptimizerSpec(lr=1e-4)
    optimizer = spec.build(named)
    rows = group_fixture(model, c)
    update(model, optimizer, named, rows, c, spec)
    clone = copy.deepcopy(model)
    other_named = parameters(clone)
    other = spec.build(other_named)
    save_optimizer(tmp_path / "optimizer", optimizer, named, spec, {"step": 1})
    load_optimizer(tmp_path / "optimizer", other, other_named, spec)
    update(model, optimizer, named, rows, c, spec)
    update(clone, other, other_named, rows, c, spec)
    assert all(torch.equal(p, other_named[n]) for n, p in named.items())
    snapshot = copy.deepcopy(model.state_dict())
    report = marginal(model, optimizer, named, rows, "g0", c, spec, target)
    assert len(report["checks"]) == 2
    assert all(torch.equal(v, model.state_dict()[n]) for n, v in snapshot.items())
    with pytest.raises(ValueError, match="configuration"):
        load_optimizer(tmp_path / "optimizer", other, other_named, replace(spec, lr=.5))


def test_curvature_cg_converges_or_rejects_and_loss_hessian_runs():
    matrix = torch.tensor([[4., 1.], [1., 3.]], dtype=torch.float64)
    rhs = torch.tensor([2., 5.], dtype=torch.float64)
    solved, stats = conjugate_gradient(lambda x: matrix @ x, rhs)
    assert torch.allclose(solved, torch.linalg.solve(matrix, rhs)) and stats["relative_residual"] < 1e-5
    with pytest.raises(ValueError, match="nonpositive"):
        conjugate_gradient(lambda x: -x, rhs)
    model, target, c = tiny_model(), target_fixture(), LossContract(group_size=2)
    named = parameters(model, ["model.layers.0.mlp.down_proj"])
    _, gradient = target.gradient(model, named)
    transformed, report = curvature_target(model, named, {"g0": group_fixture(model, c)}, c, gradient, damping=100.)
    assert report["relative_residual"] < 2e-4 and dot(transformed, transformed) > 0


def test_lens_cards_output_jacobian_and_pathway_alignment(tmp_path):
    model, bank = tiny_model(), bank_fixture()[0]
    dictionary = dictionary_fixture(bank)
    lens = lens_directions(model, dictionary, [0, 1], torch.eye(8), top_k=3)
    assert lens["jacobian_lens"] == lens["direct_unembedding_control"]
    link = output_link(model, dictionary, bank, [0], dose=1e-4)
    assert max(r["absolute_error"] for r in link["records"]) < .003
    state = {"state_id": "base", "kind": "base", "arm": "base", "seed": 0, "trainer_step": 0, "model_fingerprint": "fixture"}
    extract(model, bank, tmp_path / "cache", state, layer=0)
    cards = feature_cards(dictionary, ActivationCache(tmp_path / "cache"), [0], bank, count=2)
    assert len(cards["cards"][0]["high"]) == 2
    a = intervene(model, dictionary, bank, split="confirmation", mode="feature-scale", features=[0])
    assert pathway_report(a, a)["mean_pathway_interaction"] == 0
    mismatched = copy.deepcopy(a)
    mismatched["features"] = [1]
    with pytest.raises(ValueError, match="features"):
        pathway_report(a, mismatched)


class TinyTokenizer:
    eos_token_id = 31
    pad_token_id = 0

    def decode(self, tokens, **kwargs):
        return " ".join(str(t) for t in tokens)


def prompt_fixture():
    return [{"sample_id": "train", "family_id": "train", "tokenizer_id": "tiny", "difficulty_initial": "hard",
             "prompt_ids": [20, 21], "ground_truth": "12"}]


def test_sampling_is_seeded_noop_and_full_group_reward(tmp_path):
    model, tok = tiny_model(), TinyTokenizer()
    sampling, c = SamplingSpec(max_new_tokens=3, max_length=32), LossContract(group_size=4)
    bank = bank_fixture()[0]
    dictionary = dictionary_fixture(bank)
    first = generate_tokens(model, [20, 21], tok, sampling, 5)
    assert first == generate_tokens(model, [20, 21], tok, sampling, 5, dictionary=dictionary, features=[0], feature_scale=1.)
    group = sample_group(model, model, prompt_fixture()[0], tok, c, sampling, seed=1, group_id="s",
                         actor_id="anchor", reference_id="base", phase="screening", grader=lambda text, gold: float(gold in text))
    assert len(group) == 4 and len(validate_groups(group, c)) == 1
    assert not model.model.layers[0]._forward_hooks


def test_online_runner_uses_current_policy_and_resume_matches_uninterrupted(tmp_path):
    initial, reference, target = tiny_model(), tiny_model(), target_fixture()
    c, spec, sampling = LossContract(group_size=2), OptimizerSpec(lr=.001), SamplingSpec(max_new_tokens=2, max_length=32)
    tokenizer, prompts = TinyTokenizer(), prompt_fixture()
    observed = []

    def sampler(model, ids, _tok, _sampling, seed):
        observed.append(float(next(model.parameters()).detach().sum()))
        return [12 + seed % 2, 31]

    def launch(model, directory, stop, state=None):
        named = parameters(model)
        optimizer = spec.build(named)
        metadata = None
        if state:
            metadata = load_optimizer(state, optimizer, named, spec)["metadata"]
        return run_branch(model, reference, optimizer, named, prompts, [["train"]] * 2, c, spec, sampling, target,
                          tokenizer, lambda text, _gold: float(text.startswith("12 ")), directory,
                          actor_id="anchor", reference_id="base", seed=41, doses=[0, 1, 2],
                          sampler=sampler, stop_after=stop, resume_metadata=metadata)

    full = copy.deepcopy(initial)
    report = launch(full, tmp_path / "full", 2)
    partial = copy.deepcopy(initial)
    launch(partial, tmp_path / "partial", 1)
    continuation = launch(partial, tmp_path / "continued", 2, tmp_path / "partial/step_1/optimizer")
    assert report["optimizer_steps"] == continuation["optimizer_steps"] == 2
    assert all(torch.equal(p, dict(partial.named_parameters())[n]) for n, p in full.named_parameters())
    one = load_groups(tmp_path / "full/rollouts/step_1")[0]
    two = load_groups(tmp_path / "full/rollouts/step_2")[0]
    assert set(one).isdisjoint(two)
    assert len(set(observed)) > 1  # fresh sampling sees updated weights


def test_control_selection_missing_cells_are_explicit():
    def row(sample, score, norm=1.):
        return {"sample_id": sample, "family_id": sample, "difficulty_initial": "hard", "mean_score": score,
                "mean_gradient_norm": norm, "mean_reward": .5, "mixed_group_rate": 1., "mean_response_tokens": 5.}
    report = {"target": {"target_id": "t"}, "sample_summary": [row("a", 2.), row("b", .1), row("c", -1.), row("d", .2)]}
    plan = select_controls(report)
    assert {r["condition"] for r in plan["selected"]} == {"positive", "negative", "random-matched", "norm-matched"}
    plan = select_controls({**report, "sample_summary": [row("a", 2.), row("b", 0., norm=0.)]})
    assert len(plan["selected"]) == 1 and len(plan["missing_cells"]) == 3


def test_cli_frozen_target_score_independent_calibration(tmp_path, monkeypatch):
    model, (bank, manifest) = tiny_model(), bank_fixture()
    model.save_pretrained(tmp_path / "hf", safe_serialization=True)
    actor_id = model_fingerprint(tmp_path / "hf")
    dictionary = dictionary_fixture(bank)
    (tmp_path / "dict").mkdir()
    metadata = {"bank_id": bank[0]["bank_id"], "hook": "model.layers.0"}
    save_dictionary(tmp_path / "dict", {n: getattr(dictionary, n) for n in ("W_enc", "W_dec", "b_enc", "b_dec", "threshold")}, np.zeros(8), 2., metadata)
    _write_jsonl_new(tmp_path / "bank/bank.jsonl", bank)
    write_json(tmp_path / "bank/manifest.json", manifest)
    write_json(tmp_path / "target-spec.json", {"features": [0], "split": "discovery"})
    c = LossContract(group_size=2)
    write_json(tmp_path / "config.json", {"loss": asdict(c), "sampling": {"max_length": 32, "max_new_tokens": 3}})
    common = ["--model", str(tmp_path / "hf"), "--dictionary", str(tmp_path / "dict"), "--bank", str(tmp_path / "bank"),
              "--target", str(tmp_path / "target.json"), "--config", str(tmp_path / "config.json")]
    assert main(["freeze-target", "--dictionary", str(tmp_path / "dict"), "--bank", str(tmp_path / "bank"),
                 "--spec", str(tmp_path / "target-spec.json"), "--output", str(tmp_path / "target.json")]) == 0
    save_groups(tmp_path / "screening", group_fixture(model, c, actor_id=actor_id), c, {})
    assert main(["score", *common, "--groups", str(tmp_path / "screening"), "--output", str(tmp_path / "score.json")]) == 0
    calibration = ["calibrate", *common, "--screening-report", str(tmp_path / "score.json"),
                   "--groups", str(tmp_path / "screening"), "--output", str(tmp_path / "calibration.json")]
    with pytest.raises(SystemExit):
        main(calibration)
    save_groups(tmp_path / "fresh", group_fixture(model, c, phase="calibration", seed=6, actor_id=actor_id), c, {})
    calibration[calibration.index(str(tmp_path / "screening"))] = str(tmp_path / "fresh")
    assert main(calibration) == 0
    result = json.loads((tmp_path / "calibration.json").read_text())
    assert result["records"] and result["target"]["target_id"]
    with pytest.raises(SystemExit):
        main(calibration)  # immutable results
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from xrl_analysis.mechanisms import rollout
    tokenizer = Tokenizer(WordLevel({str(i): i for i in range(32)}, unk_token="0"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0", eos_token="31", pad_token="0")
    fast.save_pretrained(tmp_path / "tokenizer")
    monkeypatch.setattr(rollout, "math_verifier", lambda: lambda text, gold: float(gold in text))
    _write_jsonl_new(tmp_path / "prompts.jsonl", prompt_fixture())
    sampling = ["--prompts", str(tmp_path / "prompts.jsonl"), "--tokenizer", str(tmp_path / "tokenizer"), "--max-length", "32"]
    assert main(["sample", "--model", str(tmp_path / "hf"), "--reference", str(tmp_path / "hf"),
                 "--bank", str(tmp_path / "bank"), "--config", str(tmp_path / "config.json"), *sampling,
                 "--groups-per-prompt", "1", "--phase", "screening", "--output", str(tmp_path / "sampled")]) == 0
    run = ["run", *common, *sampling, "--reference", str(tmp_path / "hf"), "--prompt-id", "train", "--steps", "2"]
    assert main([*run, "--stop-after", "1", "--output", str(tmp_path / "run")]) == 0
    run[run.index(str(tmp_path / "hf"))] = str(tmp_path / "run/step_1/model")
    assert main([*run, "--optimizer-state", str(tmp_path / "run/step_1/optimizer"), "--output", str(tmp_path / "resumed")]) == 0
    assert json.loads((tmp_path / "resumed/run.json").read_text())["optimizer_steps"] == 2
    assert main(["generate-eval", "--model", str(tmp_path / "hf"), *sampling, "--config", str(tmp_path / "config.json"),
                 "--samples-per-prompt", "2", "--dictionary", str(tmp_path / "dict"), "--features", "0",
                 "--output", str(tmp_path / "generation.json")]) == 0
    assert "mean_sample_success_rate" in json.loads((tmp_path / "generation.json").read_text())

    # Fit the actual vendored lens on a tiny LOCAL Qwen, then decode the SAME SAE.
    from xrl_analysis.jlens_bridge import fit_from_xrl_rollouts
    _write_jsonl_new(tmp_path / "anchor.jsonl", [{"input": "1 2 3", "output": "4 5 6"}])
    fit_from_xrl_rollouts(tmp_path / "hf", [tmp_path / "anchor.jsonl"], tmp_path / "lens.pt",
                         tokenizer_path=tmp_path / "tokenizer", source_layers=[0], device_map="cpu", dtype="float32",
                         dim_batch=4, max_seq_len=8, skip_first=0, checkpoint_every=None)
    assert main(["lens", "--model", str(tmp_path / "hf"), "--dictionary", str(tmp_path / "dict"),
                 "--lens", str(tmp_path / "lens.pt"), "--tokenizer", str(tmp_path / "tokenizer"),
                 "--features", "0", "--top-k", "3", "--output", str(tmp_path / "lens.json")]) == 0
    assert json.loads((tmp_path / "lens.json").read_text())["jacobian_lens"][0]["feature_id"] == 0
