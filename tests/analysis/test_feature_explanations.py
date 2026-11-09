"""Real tiny-model integration and frozen-evidence boundary checks."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from xrl_analysis.chapter5.artifacts import read_json, seal
from xrl_analysis.feature_dynamics import pipeline as dynamics
from xrl_analysis.feature_explanations.contexts import context_cards
from xrl_analysis.feature_explanations.generation import evaluate_generation, freeze_generation
from xrl_analysis.feature_explanations.measure import FrozenTokenLensModel, matched_controls
from xrl_analysis.feature_explanations.plan import choose_anchors, freeze, load_plan
from xrl_analysis.feature_explanations.report import summarize
from xrl_analysis.feature_explanations.runner import job_directory, run, status
from xrl_analysis.output_dynamics import _write_jsonl_new
from xrl_analysis.sae.data import ActivationCache, CacheWriter, digest, freeze_bank, write_json
from xrl_analysis.sae.dictionary import load_dictionary, save_dictionary
from xrl_analysis.sae.model_io import local_model


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def example(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    raw, assignments = [], []
    for i, split in enumerate(("fit", "fit", "discovery", "discovery", "discovery", "discovery", "validation", "confirmation")):
        sample = f"q{i}"
        assignments.append({"sample_id": sample, "family_id": f"family-{i}", "split": split})
        raw.append({"sample_id": sample, "response_id": sample + "-r0", "tokenizer_id": "tiny",
                    "difficulty_initial": "easy", "response_start": 2,
                    "input_ids": [i + 1, 9, 12, 17, 18, 19], "source_score": 0})
    rows, manifest = freeze_bank(raw, assignments, max_positions=8)
    bank = tmp_path / "inputs" / "bank"
    bank.mkdir(parents=True)
    _write_jsonl_new(bank / "bank.jsonl", rows)
    write_json(bank / "manifest.json", manifest)
    dictionary = tmp_path / "inputs" / "dictionary"
    dictionary.mkdir()
    save_dictionary(dictionary, {"W_enc": torch.eye(8), "W_dec": torch.eye(8), "b_enc": torch.full((8,), 3.),
        "b_dec": torch.zeros(8), "threshold": torch.tensor(.001)}, np.zeros(8, dtype=np.float32), np.float32(1.),
        {"bank_id": manifest["bank_id"], "hook": "model.layers.0"})
    vocab = {f"tok{i}": i for i in range(32)}
    del vocab["tok17"]
    vocab["<script>alert(1)</script>"] = 17
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="tok0")),
        unk_token="tok0", eos_token="tok31", pad_token="tok0", bos_token="tok1")
    tokenizer_path = tmp_path / "inputs" / "tokenizer"
    tokenizer.save_pretrained(tokenizer_path)
    torch.manual_seed(11)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64, eos_token_id=31, pad_token_id=0, bos_token_id=1)).float().eval()
    base = tmp_path / "inputs" / "base"
    model.save_pretrained(base, safe_serialization=True)
    specs = []
    for arm in ("easy_only", "easy_matched"):
        path = tmp_path / "inputs" / arm
        specs.append({"root": str(path), "arm": arm, "seed": 42})
        for step in (1, 2):
            with torch.no_grad():
                model.model.layers[1].mlp.down_proj.weight.add_(.01)
            model.save_pretrained(path / f"global_step_{step}" / "actor", safe_serialization=True)
    source_config = {"schema_version": 1, "bank": str(bank), "dictionary": str(dictionary),
        "cache_roots": [], "checkpoint_roots": specs, "base_model": str(base), "seeds": [42],
        "split": "discovery", "segment": "response", "dtype": "float32", "device": "cpu", "max_length": 32,
        "contrasts": [{"id": "easy", "left": "easy_only", "right": "easy_matched"}],
        "statistics": {"effect_floor": .01, "min_support": 1, "top_k": 2, "bootstrap_draws": 100,
                       "alpha": .05, "seed": 42, "feature_chunk": 3, "inference_steps": [2]},
        "trajectory": {"features": [0, 1], "top_k": 2, "selection_step": 2, "selection_seed": 42, "max_step_gap": 1,
                       "off_threshold": .01, "on_threshold": .1, "min_late_points": 2},
        "selection_note": "prespecified tiny integration fixture"}
    source = tmp_path / "dynamics.json"
    write_json(source, source_config)
    source_root = tmp_path / "dynamics"
    dynamics.freeze(source, source_root)
    dynamics.run(source_root)
    dynamics.summarize(source_root, source_root / "summary")
    config = {"schema_version": 1, "dynamics_plan": str(source_root),
        "dynamics_report": str(source_root / "summary" / "summary.json"), "tokenizer": str(tokenizer_path),
        "tokenizer_id": "tiny", "tokenizer_note": "same synthetic vocabulary used to build the bank", "device": "cpu",
        "anchors": {"arms": ["easy_only"], "steps": [2]}, "cards": {"count": 1, "scope": "all", "position_bins": 1},
        "lens": {"max_sequences": 2, "max_seq_len": 6, "skip_first": 0, "dim_batch": 4, "top_k": 3},
        "validation": {"max_questions": 1, "scales": [0., 1.], "fd_atol": .002}}
    config_path = tmp_path / "explanations.json"
    write_json(config_path, config)
    return SimpleNamespace(config=config, config_path=config_path, root=tmp_path / "explanations", rows=rows,
                           tokenizer=tokenizer, base=base, dictionary=dictionary, source_root=source_root, tmp=tmp_path)


def test_real_lens_derivative_intervention_report_and_resume(example):
    e = example
    plan = freeze(e.config_path, e.root)
    assert len(plan["jobs"]) == 8  # five cards, base + two endpoint models
    assert {r["split"] for r in plan["fit_rows"]} == {"fit"}
    assert {r["split"] for r in plan["validation_rows"]} == {"confirmation"}
    assert all(set(r["activation_segments"]) == {"response"} for r in plan["validation_rows"])
    assert [c["control"] for c in plan["controls"]] == [2, 3]
    assert not run(e.root, max_jobs=1)["complete"]
    with pytest.raises(FileNotFoundError):
        summarize(e.root, e.root / "premature")
    assert not (e.root / "premature").exists()
    for i in range(2):
        assert run(e.root, workers=2, worker_index=i)["complete"]
    assert status(e.root)["complete"]
    assert run(e.root)["executed"] == 0
    report = summarize(e.root, e.root / "report")
    assert report["protocol"]["generation_audit"] is None
    for feature in report["features"]:
        assert feature["candidate_label"] is None
        assert len(feature["contexts"]) == 5
        assert all([p["step"] for p in t["points"]] == [0, 1, 2] for t in feature["trajectories"])
        assert len(feature["checkpoints"]) == 3
        for checkpoint in feature["checkpoints"]:
            check = checkpoint["validation"]
            assert check["self_patch_valid"]
            assert check["derivative_checks_passed"] == check["derivative_checks_total"] == 1
            if checkpoint["state"]["kind"] != "base":
                assert "restore-base" in {r["condition"] for r in check["interventions"]}
    html = (e.root / "report/index.html").read_text()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>" not in html
    assert "自由生成：未测量" in html
    model_job = next(j for j in plan["jobs"] if j["kind"] == "model")
    jacobian = job_directory(e.root, model_job) / "jacobian.npy"
    assert np.load(jacobian, allow_pickle=False).shape == (8, 8)
    jacobian.write_bytes(jacobian.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        run(e.root)


@pytest.mark.parametrize("change,match", [
    ({"tokenizer_id": "wrong"}, "tokenizer_id"),
    ({"lens": {"skip_first": 128}}, "position budget"),
    ({"validation": {"split": "discovery"}}, "held-out"),
    ({"validation": {"scales": [0., .5]}}, "self-patch"),
    ({"anchors": {"steps": [99]}}, "no requested RL"),
])
def test_reject_invalid_frozen_protocol(example, change, match):
    e = example
    e.config_path.write_text(json.dumps({**e.config, **change}))
    with pytest.raises(ValueError, match=match):
        freeze(e.config_path, e.root)
    assert not e.root.exists()


def test_input_mutation_partial_output_and_path_escape(example):
    e = example
    plan = freeze(e.config_path, e.root)
    directory = job_directory(e.root, plan["jobs"][0])
    directory.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run(e.root, max_jobs=1)
    assert status(e.root)["jobs"][0]["status"] == "partial_or_running"
    with pytest.raises(ValueError, match="invalid experiment ID"):
        job_directory(e.root, {"id": "../../escape"})
    (e.base / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="input changed"):
        load_plan(e.root)


def test_confirmation_report_cannot_select_interpretation_features(example):
    e = example
    summary_path = e.source_root / "summary/summary.json"
    summary = read_json(summary_path)
    summary["split"] = "confirmation"
    summary_path.write_text(json.dumps(summary))
    completion_path = e.source_root / "summary/completion.json"
    completion = read_json(completion_path)
    completion.pop("summary_id")
    completion["report_sha256"] = digest(summary_path)
    completion_path.write_text(json.dumps(seal(completion, "summary_id")))
    with pytest.raises(ValueError, match="completed discovery"):
        freeze(e.config_path, e.root)
    assert not e.root.exists()


def test_cache_only_anchor_requires_proven_matching_model(example):
    e = example
    first = freeze(e.config_path, e.root)
    key = next(a["state"]["key"] for a in first["anchors"] if a["state"]["kind"] == "rl")
    e.config["model_overrides"] = {key: str(e.base)}
    e.config_path.write_text(json.dumps(e.config))
    with pytest.raises(ValueError, match="no proven matching weights"):
        freeze(e.config_path, e.tmp / "bad-model")


def test_anchor_peaks_are_exact_and_never_replace_missing_steps():
    states = [{"key": "b", "kind": "base"}] + [
        {"key": f"{arm}-{step}", "kind": "rl", "arm": arm, "seed": 42, "trainer_step": step}
        for arm, steps in (("easy", [1, 2, 116]), ("matched", [1, 116])) for step in steps]
    selection = {"selection_seed": 42, "candidates": [
        {"feature_id": 7, "reason": "transient", "contrast": "e", "peak_step": 2}]}
    anchors, missing = choose_anchors(states, selection, [{"id": "e", "left": "easy", "right": "matched"}],
        {"arms": ["easy"], "seeds": [42], "steps": [116], "include_peaks": True, "include_matched": True})
    assert {a["state"]["key"] for a in anchors} == {"b", "easy-2", "easy-116", "matched-116"}
    assert missing == [{"arm": "matched", "seed": 42, "step": 2, "reason": "matched_peak"}]


def test_frozen_tokens_do_not_decode_or_reencode():
    backend = SimpleNamespace(input_device="cpu")
    wrapped = FrozenTokenLensModel(backend, [{"response_id": "r", "input_ids": [7, 4, 9]}])
    assert wrapped.encode("r", max_length=2).tolist() == [[7, 4]]


def test_context_matching_different_questions_and_no_fabricated_control(example):
    e = example
    dictionary = load_dictionary(e.dictionary)
    writer = CacheWriter(e.tmp / "context-cache", {"bank_id": e.rows[0]["bank_id"], "state_id": "fixture",
        "hook": "model.layers.0", "layer": 0, "dtype": "torch.float32"})
    for i, row in enumerate(e.rows):
        writer.add(row, np.full((len(row["activation_positions"]), 8), i / 10, dtype=np.float32))
    writer.finish()
    cache = ActivationCache(e.tmp / "context-cache")
    options = {"split": "discovery", "segment": "response", "count": 1, "position_bins": 1, "context_tokens": 2}
    card = context_cards(dictionary, cache, e.rows, [0], e.tokenizer, **options)["cards"][0]
    pair = card["examples"][0]
    assert pair["high"]["sample_id"] != pair["low"]["sample_id"]
    assert pair["high"]["activation"] > pair["low"]["activation"]
    for key in ("difficulty_initial", "segment", "position_bin"):
        assert pair["high"][key] == pair["low"][key]
    options["count"] = 10
    card = context_cards(dictionary, cache, e.rows, [0], e.tokenizer, **options)["cards"][0]
    assert all(p["low"] is None for p in card["examples"])
    controls = matched_controls(dictionary, np.array([1., *([0.] * 7)]), [0], norm_ratio=1.01, firing_ratio=1.1)
    assert controls[0]["control"] is None


def test_optional_generation_audit_and_real_paired_sampling(example):
    e = example
    row = next(r for r in e.rows if r["split"] == "confirmation")
    prompt = {k: row[k] for k in ("sample_id", "family_id", "difficulty_initial", "tokenizer_id")}
    prompt.update(prompt_ids=row["input_ids"][:row["response_start"]], ground_truth="tok12")
    path = e.tmp / "generation.jsonl"
    _write_jsonl_new(path, [prompt])
    raw = {"prompts": str(path), "samples_per_prompt": 2, "sampling": {"max_new_tokens": 2, "max_length": 16}}
    config = freeze_generation(raw, e.rows, e.tmp, "confirmation", "tiny")
    model = local_model(e.base, "cpu", "float32", attention="eager")
    result = evaluate_generation(model, e.tokenizer, load_dictionary(e.dictionary), [0], [], [0., 1.], config,
                                 grader=lambda text, truth: float(truth in text))
    assert result["self_patch_valid"]
    assert len(result["conditions"]) == 3
    assert result["conditions"][-1]["paired_delta_score"] == 0
    assert len({r["seed"] for c in result["conditions"] for r in c["records"]}) == 2
    with pytest.raises(ValueError, match="invalid math verifier"):
        evaluate_generation(model, e.tokenizer, load_dictionary(e.dictionary), [0], [], [1.], config,
                            grader=lambda *_: float("nan"))
    with pytest.raises(ValueError, match="overlaps supplied training"):
        freeze_generation({**raw, "excluded_prompts": str(path)}, e.rows, e.tmp, "confirmation", "tiny")
    bad = copy.deepcopy(prompt)
    bad["prompt_ids"][0] += 1
    path.write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match="held-out bank"):
        freeze_generation(raw, e.rows, e.tmp, "confirmation", "tiny")
