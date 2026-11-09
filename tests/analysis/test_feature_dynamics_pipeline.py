"""End-to-end arbitrary-grid readouts with one real tiny-Qwen extraction."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from xrl_analysis.feature_dynamics.pipeline import freeze, load_plan, run, status, summarize
from xrl_analysis.feature_dynamics.reduction import load_readout
from xrl_analysis.output_dynamics import _write_jsonl_new
from xrl_analysis.sae.data import CacheWriter, freeze_bank, write_json
from xrl_analysis.sae.dictionary import save_dictionary

STEPS = [1, 2, 3, 7, 11, 116]
MATCHED_STEPS = [1, 3, 7, 116]


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny_inputs(tmp_path):
    """Standalone fixture: feature analysis does not require intervention modules."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    raw, assignments = [], []
    for i, split in enumerate(("fit", "discovery", "validation", "validation", "confirmation")):
        sample = f"q{i}"
        assignments.append({"sample_id": sample, "family_id": f"family-{i}", "split": split})
        for j in range(3 if i == 2 else 1):
            raw.append({"sample_id": sample, "response_id": f"{sample}-{j}", "tokenizer_id": "tiny",
                        "difficulty_initial": "easy" if i == 3 else "frontier-hard", "response_start": 2,
                        "input_ids": [i + 1, 9, 12 + j, 17, 18, 19], "source_score": j % 2})
    rows, manifest = freeze_bank(raw, assignments, max_positions=8)
    bank = tmp_path / "inputs" / "bank"
    bank.mkdir(parents=True)
    _write_jsonl_new(bank / "bank.jsonl", rows)
    write_json(bank / "manifest.json", manifest)
    dictionary = tmp_path / "inputs" / "dictionary"
    dictionary.mkdir()
    state = {"W_enc": torch.eye(8), "W_dec": torch.eye(8), "b_enc": torch.full((8,), 3.),
             "b_dec": torch.zeros(8), "threshold": torch.tensor(.001)}
    save_dictionary(dictionary, state, np.zeros(8, dtype=np.float32), np.float32(1.),
                    {"bank_id": manifest["bank_id"], "hook": "model.layers.0"})
    torch.manual_seed(11)
    config = Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                        eos_token_id=31, pad_token_id=0, bos_token_id=1)
    config._attn_implementation = "eager"
    model = Qwen2ForCausalLM(config).float().eval()
    base = tmp_path / "inputs" / "base"
    model.save_pretrained(base, safe_serialization=True)
    return SimpleNamespace(rows=rows, bank=bank, dictionary=dictionary, base=base)


@pytest.fixture
def dynamics_inputs(tiny_inputs, tmp_path):
    inputs = tiny_inputs
    caches = tmp_path / "cached-activations"
    for arm, steps in (("easy_only", STEPS), ("easy_matched", MATCHED_STEPS)):
        for step in steps:
            state_id = f"{arm}/seed42/global_step_{step}"
            state = {"state_id": state_id, "kind": "rl", "arm": arm, "seed": 42,
                     "trainer_step": step, "model_fingerprint": f"fixture-{arm}-{step}"}
            writer = CacheWriter(caches / f"{arm}-{step}", {
                "bank_id": inputs.rows[0]["bank_id"], "state_id": state_id, "state": state,
                "hook": "model.layers.0", "layer": 0, "dtype": "torch.float32"})
            for row in inputs.rows:
                # q2 has three responses (0,1,2); q3 has one response (9).
                # Equal-question aggregation must differ from pooling responses.
                value = float(row["response_id"].rsplit("-", 1)[-1]) if row["sample_id"] == "q2" else 9.
                value += step / 1000
                if arm == "easy_matched" and step != 1:
                    value += .05
                writer.add(row, np.full((len(row["activation_positions"]), 8), value, dtype=np.float32))
            writer.finish()
    config = {"schema_version": 1, "bank": str(inputs.bank), "dictionary": str(inputs.dictionary),
              "cache_roots": [str(caches)], "checkpoint_roots": [], "base_model": str(inputs.base),
              "seeds": [42], "split": "validation", "segment": "response", "dtype": "float32",
              "device": "cpu", "max_length": 32, "encode_batch_size": 3,
              "contrasts": [{"id": "easy", "left": "easy_only", "right": "easy_matched"}],
              "statistics": {"effect_floor": .01, "min_support": 1, "top_k": 2,
                             "bootstrap_draws": 100, "alpha": .05, "seed": 42,
                             "feature_chunk": 3, "inference_steps": [116]},
              "trajectory": {"features": [0, 1], "top_k": 2, "selection_step": 116,
                             "selection_seed": 42, "off_threshold": .01, "on_threshold": .1,
                             "min_late_points": 2, "max_step_gap": 10},
              "selection_note": "Prespecified synthetic features; only endpoint inference."}
    source = tmp_path / "dynamics-config.json"
    source.write_text(json.dumps(config))
    return {"inputs": inputs, "config": config, "source": source, "root": tmp_path / "dynamics-run"}


def test_dense_freeze_real_hf_workers_summary_plot_and_resume(dynamics_inputs):
    data = dynamics_inputs
    root = data["root"]
    plan = freeze(data["source"], root)
    assert len(plan["states"]) == 11
    gap = plan["pairing_gaps"][0]
    assert gap["left_only_steps"] == [2, 11]
    assert gap["common_steps"] == MATCHED_STEPS
    assert all(c["infer"] == (c["step"] == 116) for c in plan["comparisons"])
    first = run(root, max_states=1)
    assert first["executed"] == 1 and not first["complete"]
    incomplete_summary = root / "not-ready"
    with pytest.raises(FileNotFoundError):
        summarize(root, incomplete_summary)
    assert not incomplete_summary.exists()
    before = {p.parent.name for p in (root / "readouts").glob("*/manifest.json")}
    executed = first["executed"]
    for worker in range(3):
        outcome = run(root, workers=3, worker_index=worker)
        assert outcome["complete"]
        expected = {s["key"] for i, s in enumerate(plan["states"]) if i % 3 == worker}
        after = {p.parent.name for p in (root / "readouts").glob("*/manifest.json")}
        assert after - before == expected - before
        assert outcome["assigned"] == len(expected)
        executed += outcome["executed"]
        before = after
    assert executed == 11
    assert before == {s["key"] for s in plan["states"]}
    base = next(s for s in plan["states"] if s["kind"] == "base")
    assert list((root / "prepared" / base["key"]).rglob("model.safetensors")) == []
    assert (root / "prepared" / base["key"] / "preparation.json").is_file()
    selected = next(s for s in plan["states"] if s["arm"] == "easy_only" and s["trainer_step"] == 3)
    readout = load_readout(root / "readouts" / selected["key"])
    assert [q["responses"] for q in readout["manifest"]["questions"]] == [3, 1]
    np.testing.assert_allclose(readout["mean_activation"][:, 0], [4.003, 12.003], atol=1e-6)
    report = summarize(root, root / "summary")
    assert (root / "summary" / "feature_similarity.csv").is_file()
    assert (root / "summary" / "feature_overlap_topk.csv").is_file()
    assert {r["step"] for r in report["similarities"]} == set(MATCHED_STEPS)
    assert {r["kind"] for r in report["similarities"]} == {"cross_arm"}
    trajectory = next(t for t in report["trajectories"] if t["arm"] == "easy_only" and t["feature_id"] == 0)
    assert [p["step"] for p in trajectory["points"]] == [0, *STEPS]
    assert next(p for p in trajectory["points"] if p["step"] == 3)["amplitude"] == pytest.approx(8.003, abs=1e-6)
    assert next(p for p in trajectory["points"] if p["step"] == 3)["conditional_mean_activation"] == pytest.approx(8.003, abs=1e-6)
    for comparison in report["comparisons"]:
        all_cell = next(c for c in comparison["cells"] if c["stratum"] == "all")
        assert all_cell["infer"] == (comparison["step"] == 116)
        assert all_cell["questions"] == 2
    zero = next(c for c in report["comparisons"] if c["kind"] == "matched" and c["step"] == 1)
    assert next(c for c in zero["cells"] if c["stratum"] == "all")["top_k_mass"] is None
    from xrl_analysis.feature_dynamics.plotting import render_report
    rendered = render_report(root / "summary" / "summary.json", root / "figures")
    assert all(p["layout"]["overlaps"] == 0 for p in rendered["pages"])
    trajectory_page = next(p for p in rendered["pages"] if p["kind"] == "trajectories")
    assert next(s for s in trajectory_page["series"] if s["arm"] == "easy_only")["steps"] == [0, *STEPS]
    resumed = run(root)
    assert resumed["complete"] and resumed["executed"] == 0 and resumed["verified"] == 11
    assert all(s["status"] == "completed_manifest_present" for s in status(root)["states"])
    with pytest.raises(FileExistsError):
        summarize(root, root / "summary")


def test_discovery_selection_can_be_frozen_for_confirmation(dynamics_inputs):
    data = dynamics_inputs
    config = copy.deepcopy(data["config"])
    config["split"] = "discovery"
    config["trajectory"].pop("features")
    data["source"].write_text(json.dumps(config))
    discovery = data["root"]
    freeze(data["source"], discovery)
    run(discovery)
    selected = summarize(discovery, discovery / "summary")["selection"]
    assert selected["features"] == [0, 1]
    config["split"] = "confirmation"
    data["source"].write_text(json.dumps(config))
    confirmation = discovery.parent / "confirmation-run"
    with pytest.raises(ValueError, match="automatic feature selection is restricted"):
        freeze(data["source"], confirmation)
    assert not confirmation.exists()
    config["trajectory"]["feature_selection_file"] = str(discovery / "summary" / "feature_selection.json")
    data["source"].write_text(json.dumps(config))
    plan = freeze(data["source"], confirmation)
    assert plan["config"]["trajectory"]["features"] == selected["features"]
    run(confirmation)
    report = summarize(confirmation, confirmation / "summary")
    assert report["selection"]["features"] == selected["features"]
    assert report["selection"]["source_selection"] == config["trajectory"]["feature_selection_file"]
    assert all(not cell["infer"] for c in report["comparisons"] for cell in c["cells"])
    assert any(cell["inference_unavailable"] for c in report["comparisons"] for cell in c["cells"])


def test_input_readout_and_partial_state_rejected(dynamics_inputs):
    data = dynamics_inputs
    root = data["root"]
    plan = freeze(data["source"], root)
    run(root)
    readout = root / "readouts" / plan["states"][0]["key"]
    values = readout / "mean_activation.npy"
    original = values.read_bytes()
    values.write_bytes(original + b"tamper")
    with pytest.raises(ValueError, match="question readout changed"):
        run(root)
    with pytest.raises(ValueError, match="question readout changed"):
        summarize(root, root / "summary")
    values.write_bytes(original)
    manifest = readout / "manifest.json"
    manifest.unlink()
    with pytest.raises(FileExistsError):
        run(root)
    with pytest.raises(FileNotFoundError):
        summarize(root, root / "summary")
    dictionary_manifest = data["inputs"].dictionary / "manifest.json"
    # The dictionary path is frozen, including any added file.
    dictionary_manifest.write_text('{"tampered": true}')
    with pytest.raises(ValueError, match="frozen input changed"):
        load_plan(root)


def test_empty_frozen_feature_list_allows_confirmation_without_selection(dynamics_inputs):
    data = dynamics_inputs
    config = copy.deepcopy(data["config"])
    config["split"] = "confirmation"
    config["trajectory"]["features"] = []
    data["source"].write_text(json.dumps(config))
    plan = freeze(data["source"], data["root"])
    assert plan["config"]["trajectory"]["features"] == []
    with pytest.raises(ValueError, match="worker_index"):
        run(data["root"], workers=2, worker_index=2)


def test_output_symlink_cannot_escape_run(dynamics_inputs, tmp_path):
    data = dynamics_inputs
    freeze(data["source"], data["root"])
    outside = tmp_path / "outside"
    outside.mkdir()
    (data["root"] / "readouts").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escape"):
        run(data["root"])
    assert not list(outside.iterdir())


def test_transient_selection_full_pipeline_ignores_other_seed_and_future(dynamics_inputs):
    data = dynamics_inputs
    inputs = data["inputs"]
    cache_root = data["root"].parent / "transient-caches"
    for seed in (42, 43):
        for arm in ("frontier_only", "frontier_matched"):
            for step in (1, 3, 116, 117):
                state_id = f"{arm}/seed{seed}/step{step}"
                state = {"state_id": state_id, "kind": "rl", "arm": arm, "seed": seed, "trainer_step": step,
                         "model_fingerprint": state_id}
                writer = CacheWriter(cache_root / f"{arm}-{seed}-{step}", {
                    "bank_id": inputs.rows[0]["bank_id"], "state_id": state_id, "state": state,
                    "hook": "model.layers.0", "layer": 0, "dtype": "torch.float32"})
                values = np.ones(8, dtype=np.float32)
                if arm == "frontier_only":
                    if seed == 43:
                        values[7] += 100
                    elif step == 117:
                        values[6] += 100
                    elif step == 116:
                        values[1] += 2
                    elif step == 3:
                        values[0] += 4
                for row in inputs.rows:
                    writer.add(row, np.tile(values, (len(row["activation_positions"]), 1)))
                writer.finish()
    config = data["config"]
    config.update(cache_roots=[str(cache_root)], seeds=[42, 43], split="discovery",
                  contrasts=[{"id": "frontier", "left": "frontier_only", "right": "frontier_matched"}],
                  similarity={"arms": ["frontier_only"], "top_ks": [1, 2], "cross_seed": True})
    config["trajectory"].pop("features")
    config["trajectory"].update(selection_mode="endpoint_and_transient", top_k=1, transient_top_k=1)
    data["source"].write_text(json.dumps(config))
    freeze(data["source"], data["root"])
    run(data["root"])
    report = summarize(data["root"], data["root"] / "summary")
    assert report["selection"]["features"] == [1, 0]
    assert [c["reason"] for c in report["selection"]["candidates"]] == ["endpoint", "transient"]
    assert report["selection"]["candidates"][1]["peak_step"] == 3
    assert {r["step"] for r in report["similarities"]} == {1, 3, 116, 117}
    assert {r["basis"] for r in report["similarities"]} == {"base", "matched"}
    assert {r["kind"] for r in report["similarities"]} == {"cross_seed"}
    # Confirmation keeps the complete frozen union, without new peak selection.
    config["split"] = "confirmation"
    config["trajectory"]["feature_selection_file"] = str(data["root"] / "summary" / "feature_selection.json")
    data["source"].write_text(json.dumps(config))
    confirmation = data["root"].parent / "transient-confirmation"
    freeze(data["source"], confirmation)
    run(confirmation)
    confirmed = summarize(confirmation, confirmation / "summary")
    assert confirmed["selection"]["features"] == [1, 0]
    assert "candidates" not in confirmed["selection"]


@pytest.mark.parametrize("section,field,value", [
    ("similarity", "top_ks", [0]), ("similarity", "top_ks", [1, 1]),
    ("similarity", "arms", ["absent_arm"]), ("similarity", "cross_seed", 1),
    ("trajectory", "selection_mode", "confirmation_peak"), ("trajectory", "transient_top_k", 0),
])
def test_new_config_validation_precedes_execution(dynamics_inputs, section, field, value):
    data = dynamics_inputs
    data["config"].setdefault(section, {})[field] = value
    data["source"].write_text(json.dumps(data["config"]))
    with pytest.raises(ValueError):
        freeze(data["source"], data["root"])
    assert not data["root"].exists()
