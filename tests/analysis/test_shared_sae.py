from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from xrl_analysis.output_dynamics import _write_jsonl_new
from xrl_analysis.sae.__main__ import main
from xrl_analysis.sae.data import ActivationCache, BalancedStream, CacheWriter, compatible, freeze_bank, load_bank, within, write_json
from xrl_analysis.sae.dictionary import FrozenDictionary, load_dictionary, resolve_config, train, vendor_module
from xrl_analysis.sae.evaluation import compare, evaluate
from xrl_analysis.sae.model_io import extract, intervene, local_model


def bank_fixture():
    rows, assignments = [], []
    for i, split in enumerate(("fit", "fit", "validation", "validation", "discovery", "confirmation")):
        assignments.append({"sample_id": f"q{i}", "family_id": f"family{i}", "split": split})
        for j in range(1 if i % 2 else 3):
            rows.append({"sample_id": f"q{i}", "response_id": f"q{i}-r{j}", "tokenizer_id": "fixture",
                         "difficulty_initial": "hard" if i % 2 else "easy", "response_start": 2,
                         "input_ids": [i + 1, 9, j + 12, 20, 21, 22], "source_score": j % 2})
    return rows, assignments


def frozen():
    rows, assignments = bank_fixture()
    return freeze_bank(rows, assignments, max_positions=4)[0]


def cache_fixture(path, records, state_id="base", shift=0.):
    state = {"kind": "base" if state_id == "base" else "rl", "model_fingerprint": state_id}
    writer = CacheWriter(path, {"bank_id": records[0]["bank_id"], "state_id": state_id,
                                "state": state, "hook": "model.layers.0", "layer": 0}, shard_rows=10)
    for i, row in enumerate(records):
        rng = np.random.default_rng(i)
        values = rng.uniform(.1, 2., (len(row["activation_positions"]), 4)).astype(np.float32) + shift
        writer.add(row, values)
    writer.finish()
    return ActivationCache(path)


def identity_dictionary(records):
    return FrozenDictionary({"W_enc": torch.eye(4), "W_dec": torch.eye(4), "b_enc": torch.zeros(4),
                             "b_dec": torch.zeros(4), "threshold": torch.tensor(0.)},
                            np.zeros(4), 1., {"bank_id": records[0]["bank_id"], "hook": "model.layers.0",
                                              "dictionary_id": "identity"})


def test_bank_is_fixed_without_correctness_selection_and_detects_leakage():
    rows, assignments = bank_fixture()
    bank, manifest = freeze_bank(rows, assignments, max_positions=4)
    assert len(bank) == len(rows)
    assert {r["source_score"] for r in bank} == {0, 1}
    assert [r["input_ids"] for r in bank] == [r["input_ids"] for r in rows]
    again, m = freeze_bank(list(reversed(rows)), list(reversed(assignments)), max_positions=4)
    assert again == bank and m["bank_id"] == manifest["bank_id"]
    assert all(len(r["activation_positions"]) == 4 for r in bank)
    leaked = copy.deepcopy(assignments)
    leaked[2]["family_id"] = leaked[0]["family_id"]
    with pytest.raises(ValueError, match="family spans"):
        freeze_bank(rows, leaked)
    with pytest.raises(ValueError, match="excluded"):
        freeze_bank(rows, assignments, excluded_ids=["q0"])
    bad = copy.deepcopy(rows)
    for r in bad:
        if r["sample_id"] == "q2":
            r["input_ids"][:2] = rows[0]["input_ids"][:2]
    with pytest.raises(ValueError, match="prompt tokens span"):
        freeze_bank(bad, assignments)


def test_bank_cli_and_mutation_detection(tmp_path):
    rows, assignments = bank_fixture()
    _write_jsonl_new(tmp_path / "input.jsonl", rows)
    _write_jsonl_new(tmp_path / "assignments.jsonl", assignments)
    command = ["freeze-bank", "--records", str(tmp_path / "input.jsonl"), "--assignments",
               str(tmp_path / "assignments.jsonl"), "--output", str(tmp_path / "bank")]
    assert main(command) == 0
    result, _ = load_bank(tmp_path / "bank")
    assert len(result) == len(rows)
    with pytest.raises(SystemExit):
        main(command)
    p = tmp_path / "bank/bank.jsonl"
    altered = p.read_text().replace('"input_ids":[1,9,', '"input_ids":[2,9,', 1)
    p.write_text(altered)
    with pytest.raises(ValueError, match="contents changed"):
        load_bank(tmp_path / "bank")


def test_cache_alignment_hashes_and_path_boundary(tmp_path):
    rows = frozen()
    a = cache_fixture(tmp_path / "a", rows)
    b = cache_fixture(tmp_path / "b", rows, "step4")
    compatible([a, b])
    with pytest.raises(ValueError, match="duplicate state"):
        compatible([a, a])
    with pytest.raises(ValueError, match="escapes"):
        within(tmp_path, "../outside.npy")
    file = tmp_path / "a/shard-00000.npy"
    with file.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="shard changed"):
        ActivationCache(tmp_path / "a")


def test_sampler_balances_states_difficulty_and_questions_not_token_counts(tmp_path):
    rows = frozen()
    a = cache_fixture(tmp_path / "a", rows)
    b = cache_fixture(tmp_path / "b", rows, "step4", shift=10.)
    stream = BalancedStream([a, b], seed=9)
    data = stream.batch(6000)
    assert .46 < np.mean(data[:, 0] > 5) < .54
    assert np.array_equal(BalancedStream([a, b], seed=9).batch(10), data[:10])
    # q0 has three responses, q1 has one; each difficulty/question still has
    # probability 1/2, and discovery/confirmation never enter the stream.
    assert len(stream.tree[0]) == 2
    assert sorted(len(layer[0]) for layer in stream.tree[0]) == [1, 3]

    # Observe the actual distribution despite a 3:1 response-count imbalance.
    a.read = lambda row: np.full((row["count"], 4), int(row["sample_id"][1:]), dtype=np.float32)
    b.read = lambda row: np.full((row["count"], 4), 10 + int(row["sample_id"][1:]), dtype=np.float32)
    sampled = BalancedStream([a, b], seed=9).batch(6000)[:, 0]
    assert set(sampled) == {0., 1., 10., 11.}
    for value in (0, 1, 10, 11):
        assert .22 < np.mean(sampled == value) < .28


def test_frozen_threshold_is_batch_independent_and_patch_keeps_residual():
    rows = frozen()
    d = identity_dictionary(rows)
    d.threshold.fill_(.5)
    h = torch.tensor([[-2., .4, .7, 2.], [1., -1., .2, .8], [.9, .6, -.3, .1]])
    assert torch.equal(d.encode(h), torch.cat([d.encode(x[None]) for x in h]))
    assert torch.equal(d.encode(h)[[2, 0, 1]], d.encode(h[[2, 0, 1]]))
    assert torch.equal(d.patch(h, [0, 2], scale=1.), h)
    patched = d.patch(h, [2], scale=0.)
    assert torch.equal(patched[:, :2], h[:, :2])
    assert torch.equal(patched[:, 2], h[:, 2] - d.encode(h)[:, 2])
    residual = h - d(h)
    target = d.encode(h).clone()
    target[:, 2] = 0
    assert torch.allclose(patched, d.decode(target) + residual)
    assert torch.equal(d.patch(h, [2], replacement=d.encode(h)[:, [2]]), h)
    with pytest.raises(ValueError, match="feature IDs"):
        d.patch(h, [-1])


def test_reconstruction_and_change_reconstruction_are_separate(tmp_path):
    rows = frozen()
    a = cache_fixture(tmp_path / "a", rows)
    b = cache_fixture(tmp_path / "b", rows, "identical")
    c = cache_fixture(tmp_path / "c", rows, "changed", shift=.25)
    d = identity_dictionary(rows)
    quality, _ = evaluate(d, a)
    assert all(cell["mse"] == 0 for cell in quality["cells"])
    identical, _ = compare(d, a, b)
    assert all(not cell["change_resolved"] and cell["delta_nmse"] is None for cell in identical["cells"])
    changed, arrays = compare(d, a, c)
    assert all(cell["change_resolved"] and cell["delta_nmse"] < 1e-12 for cell in changed["cells"])
    assert np.allclose(arrays["mean_delta_activation"], .25)
    with pytest.raises(ValueError, match="non-fit"):
        evaluate(d, a, "fit")


def test_quality_averages_questions_before_population(tmp_path):
    source, assignments = bank_fixture()
    for row in source:
        row["difficulty_initial"] = "easy"
    rows, _ = freeze_bank(source, assignments, max_positions=4)
    writer = CacheWriter(tmp_path / "cache", {"bank_id": rows[0]["bank_id"], "state_id": "base",
                                             "state": {"kind": "base"}, "hook": "model.layers.0", "layer": 0})
    for row in rows:
        # Validation: q2 has three responses 1,3,5; q3 has one response 9.
        value = (1 + 2 * int(row["response_id"][-1])) if row["sample_id"] == "q2" else 9
        writer.add(row, np.full((len(row["activation_positions"]), 4), value, dtype=np.float32))
    writer.finish()
    report, arrays = evaluate(identity_dictionary(rows), ActivationCache(tmp_path / "cache"))
    assert all(cell["questions"] == 2 for cell in report["cells"])
    assert np.allclose(arrays["mean_activation"], 6.)


@pytest.mark.parametrize("architecture,base_only", [("matryoshka", False), ("batchtopk", False), ("matryoshka", True)])
def test_vendor_training_exact_budget_initialized_threshold_and_reload(tmp_path, architecture, base_only):
    rows = frozen()
    a = cache_fixture(tmp_path / "a", rows)
    b = cache_fixture(tmp_path / "b", rows, "step4", shift=.2)
    config = {"architecture": architecture, "base_only": base_only, "exposures": 193,
              "batch_size": 16, "expansion": 4, "k": 3, "seed": 7,
              "preprocess_exposures": 64, "lr": .005}
    out = tmp_path / "sae"
    metadata = train([a, b], config, out)
    assert metadata["exposures"] == 193
    assert metadata["config"]["steps"] == 13
    assert len(metadata["source_states"]) == (1 if base_only else 2)
    logs = [json.loads(line) for line in (out / "training.jsonl").read_text().splitlines()]
    assert len(logs) == 13 and logs[-1]["exposures"] == 193
    d = load_dictionary(out)
    assert torch.isfinite(d.threshold) and d.threshold >= 0
    h = torch.tensor(np.asarray(a.read(a.index[0])))
    assert torch.allclose(d.encode(h), torch.cat([d.encode(x[None]) for x in h]), atol=1e-6)
    assert all(np.isfinite(c["mse"]) for c in evaluate(d, a)[0]["cells"])


def test_pilot_schedule_initializes_threshold_before_training_ends():
    c = resolve_config({}, 1536)
    assert c["steps"] == 489
    assert c["threshold_start_step"] == 24 < c["steps"] - 1
    with pytest.raises(ValueError, match=">=3"):
        resolve_config({"exposures": 32}, 4)


@pytest.mark.parametrize("architecture", ["matryoshka", "batchtopk"])
def test_frozen_inference_matches_vendored_threshold_encoder(architecture):
    module = vendor_module(architecture)
    if architecture == "matryoshka":
        ae = module.MatryoshkaBatchTopKSAE(4, 16, 3, [3, 13])
    else:
        ae = module.BatchTopKSAE(4, 16, 3)
    ae.threshold.fill_(.3)
    center, scale = torch.tensor([.1, .2, .3, .4]), 2.
    frozen_ae = FrozenDictionary(ae.state_dict(), center, scale)
    h = torch.randn(7, 4)
    z = ae.encode((h - center) / scale, use_threshold=True)
    assert torch.allclose(frozen_ae.encode(h), z, atol=1e-6)
    assert torch.allclose(frozen_ae(h), ae.decode(z) * scale + center, atol=1e-6)


def test_local_model_rejects_index_path_escape_before_loading(tmp_path):
    write_json(tmp_path / "model.safetensors.index.json", {"weight_map": {"weight": "../outside.safetensors"}})
    with pytest.raises(ValueError, match="escapes"):
        local_model(tmp_path, "cpu", "float32")


class DecoderBlock(torch.nn.Module):
    def forward(self, x):
        return (torch.tanh(x.cumsum(dim=1)),)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(2)
        self.embedding = torch.nn.Embedding(32, 4)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([DecoderBlock()])
        self.head = torch.nn.Linear(4, 32)
        self.lengths = []

    def forward(self, input_ids, attention_mask, use_cache=False):
        self.lengths.append(input_ids.shape[1])
        assert attention_mask.eq(1).all() and not use_cache
        x = self.embedding(input_ids)
        for layer in self.model.layers:
            x = layer(x)[0]
        return SimpleNamespace(logits=self.head(x))


def test_extraction_reads_full_context_and_hook_cleanup_and_noop_ce(tmp_path):
    records, model = frozen(), TinyModel()
    state = {"state_id": "base", "kind": "base", "arm": "base", "seed": 0,
             "trainer_step": 0, "model_fingerprint": "fixture"}
    extract(model, records, tmp_path / "cache", state)
    cache = ActivationCache(tmp_path / "cache")
    assert model.lengths == [len(r["input_ids"]) for r in records]
    assert not model.model.layers[0]._forward_hooks
    row = records[0]
    expected = torch.tanh(model.embedding(torch.tensor([row["input_ids"]])).cumsum(1))
    assert np.allclose(cache.read(cache.index[0]), expected[0, row["activation_positions"]].detach().numpy())
    d = identity_dictionary(records)
    report = intervene(model, d, records, mode="noop")
    assert all(r["delta_ce"] == 0. for r in report["records"])
    self_patch = intervene(model, d, records, mode="feature-scale", features=[0, 1], scale=1.)
    assert all(r["delta_ce"] == 0. for r in self_patch["records"])
    restored = intervene(model, d, records, mode="restore", features=[0, 1], donor=cache)
    assert all(r["delta_ce"] == 0. for r in restored["records"])
    with pytest.raises(ValueError, match="do not truncate"):
        extract(model, records, tmp_path / "short", state, max_length=3)
    assert not model.model.layers[0]._forward_hooks


def test_local_hf_cli_extraction_training_and_intervention(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    rows, assignments = bank_fixture()
    records, manifest = freeze_bank(rows, assignments, max_positions=4)
    bank = tmp_path / "bank"
    bank.mkdir()
    _write_jsonl_new(bank / "bank.jsonl", records)
    write_json(bank / "manifest.json", manifest)
    torch.manual_seed(3)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=16,
                                       num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                       max_position_embeddings=32))
    model.save_pretrained(tmp_path / "hf", safe_serialization=True)
    write_json(tmp_path / "state.json", {"state_id": "base", "kind": "base", "arm": "base", "seed": 0, "trainer_step": 0})
    assert main(["extract", "--model", str(tmp_path / "hf"), "--bank", str(bank), "--state", str(tmp_path / "state.json"),
                 "--output", str(tmp_path / "cache"), "--dtype", "float32"]) == 0
    write_json(tmp_path / "caches.json", ["cache"])
    write_json(tmp_path / "config.json", {"exposures": 96, "batch_size": 16, "expansion": 2,
                                           "k": 2, "preprocess_exposures": 32})
    command = ["train", "--cache-list", str(tmp_path / "caches.json"), "--config", str(tmp_path / "config.json"),
               "--output", str(tmp_path / "dictionary")]
    assert main([*command, "--dry-run"]) == 0
    assert not (tmp_path / "dictionary").exists()
    assert main(command) == 0
    assert main(["evaluate", "--cache", str(tmp_path / "cache"), "--dictionary", str(tmp_path / "dictionary"),
                 "--output", str(tmp_path / "evaluation")]) == 0
    assert (tmp_path / "evaluation/features.npz").is_file()
    assert main(["intervene", "--model", str(tmp_path / "hf"), "--bank", str(bank), "--dictionary",
                 str(tmp_path / "dictionary"), "--output", str(tmp_path / "noop.json"), "--dtype", "float32"]) == 0
    report = json.loads((tmp_path / "noop.json").read_text())
    assert all(r["delta_ce"] == 0 for r in report["records"])
