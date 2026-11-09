from __future__ import annotations

import copy
import json
import shutil

import numpy as np
import pytest
import torch

from xrl_analysis.feature_dynamics.inventory import checkpoint_format, discover, verify_inventory
from xrl_analysis.feature_dynamics.prepare import _merge_parameter, _restricted_shard, prepare_state
from xrl_analysis.output_dynamics import _write_jsonl_new
from xrl_analysis.sae.data import ActivationCache, CacheWriter, freeze_bank, write_json
from xrl_analysis.sae.dictionary import save_dictionary
from xrl_analysis.sae.model_io import model_fingerprint


@pytest.fixture
def assets(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    rows, assignments = [], []
    for i, split in enumerate(("fit", "discovery", "confirmation")):
        rows.append({"sample_id": f"q{i}", "response_id": f"r{i}", "tokenizer_id": "tiny",
                     "difficulty_initial": "easy", "response_start": 2, "input_ids": [i + 1, 4, 5, 6]})
        assignments.append({"sample_id": f"q{i}", "family_id": f"f{i}", "split": split})
    rows, manifest = freeze_bank(rows, assignments, max_positions=3)
    bank = tmp_path / "bank"
    bank.mkdir()
    write_json(bank / "manifest.json", manifest)
    _write_jsonl_new(bank / "bank.jsonl", rows)
    dictionary = tmp_path / "dictionary"
    dictionary.mkdir()
    state = {"W_enc": torch.eye(8), "W_dec": torch.eye(8), "b_enc": torch.zeros(8),
             "b_dec": torch.zeros(8), "threshold": torch.tensor(0.)}
    save_dictionary(dictionary, state, np.zeros(8, dtype=np.float32), 1.,
                    {"bank_id": manifest["bank_id"], "hook": "model.layers.0"})
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=24, hidden_size=8, intermediate_size=16,
                                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                      max_position_embeddings=64, tie_word_embeddings=False))
    model_dir = tmp_path / "model"
    model.save_pretrained(model_dir, safe_serialization=True)
    config = {"bank": str(bank), "dictionary": str(dictionary), "seeds": [42],
              "contrasts": [{"id": "easy", "left": "easy_only", "right": "easy_matched"}]}
    return {"root": tmp_path, "rows": rows, "config": config, "model": model, "model_dir": model_dir}


def cached(assets, path, arm, step, *, seed=42, kind="rl", fingerprint="fixture", hook="model.layers.0"):
    state_id = f"{arm}/seed{seed}/global_step_{step}"
    state = {"state_id": state_id, "kind": kind, "arm": arm, "seed": seed,
             "trainer_step": step, "model_fingerprint": fingerprint}
    writer = CacheWriter(path, {"bank_id": assets["rows"][0]["bank_id"], "state_id": state_id,
                                "state": state, "hook": hook, "layer": 0, "dtype": "torch.float32"})
    for row in assets["rows"]:
        writer.add(row, np.full((len(row["activation_positions"]), 8), .1, dtype=np.float32))
    writer.finish()
    return path


def test_dense_seed42_caches_are_retained_and_exact_pairing_only(assets):
    root = assets["root"] / "caches"
    steps = [1, 2, 3, 4, 8, 10, 16, 50, 64, 116]
    for step in steps:
        cached(assets, root / f"irrelevant-name-{step}", "easy_only", step)
    for step in (1, 4, 116):
        cached(assets, root / f"matched-{step}", "easy_matched", step)
    cached(assets, root / "seed43", "easy_only", 7, seed=43)
    cached(assets, root / "base", "base", 0, seed=None, kind="base")
    inventory = discover({**assets["config"], "cache_roots": [str(root), str(root / "base")]})
    assert len(inventory["states"]) == 14
    assert all("/" not in s["key"] for s in inventory["states"])
    assert all(s["extraction_dtype"] == "torch.float32" for s in inventory["states"])
    cell = next(c for c in inventory["coverage"] if c["arm"] == "easy_only")
    assert cell["cached_steps"] == steps
    assert cell["discovered_steps"] == steps
    assert inventory["pairing"][0]["paired_steps"] == [1, 4, 116]
    assert inventory["pairing"][0]["left_only_steps"] == [2, 3, 8, 10, 16, 50, 64]
    assert inventory["excluded"][0]["reason"] == "training_seed_not_selected"
    verify_inventory(inventory)


def test_other_hook_is_reported_but_selected_corruption_is_rejected(assets):
    root = assets["root"] / "caches"
    selected = cached(assets, root / "selected", "easy_only", 3)
    cached(assets, root / "other", "easy_only", 5, hook="model.layers.1")
    config = {**assets["config"], "cache_roots": [str(root)]}
    inventory = discover(config)
    assert inventory["excluded"][0]["reason"] == "different_bank_or_hook"
    with (selected / "shard-00000.npy").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="shard changed"):
        discover(config)
    with pytest.raises(ValueError, match="shard changed"):
        verify_inventory(inventory)


def test_duplicate_coordinate_conflict_is_not_guessed(assets):
    root = assets["root"] / "caches"
    cached(assets, root / "one", "easy_only", 3, fingerprint="one")
    cached(assets, root / "two", "easy_only", 3, fingerprint="two")
    with pytest.raises(ValueError, match="conflicting activation caches"):
        discover({**assets["config"], "cache_roots": [str(root)]})


def test_checkpoint_scan_has_no_fixed_grid_and_reports_incomplete(assets):
    root = assets["root"] / "checkpoints"
    for step in (3, 11, 57, 116):
        shutil.copytree(assets["model_dir"], root / f"global_step_{step}/actor")
    partial = root / "global_step_9/actor"
    partial.mkdir(parents=True)
    write_json(partial / "fsdp_config.json", {"world_size": 2})
    torch.save({"x": torch.zeros(1)}, partial / "model_world_size_2_rank_0.pt")
    config = {**assets["config"], "base_model": str(assets["model_dir"]),
              "checkpoint_roots": [{"root": str(root), "arm": "easy_only", "seed": 42}]}
    inventory = discover(config)
    assert inventory["coverage"][0]["discovered_steps"] == [3, 11, 57, 116]
    assert inventory["excluded"][0]["reason"] == "missing_fsdp_weight_shards"
    verify_inventory(inventory)
    config["checkpoint_roots"][0]["pattern"] = "../*"
    with pytest.raises(ValueError, match="inside its root"):
        discover(config)


def test_discovery_keeps_global_step_zero_explicit_until_verified_alias_policy(assets):
    """A directory named step 0 alone never turns an RL checkpoint into the base."""
    root = assets["root"] / "checkpoints"
    for step in (0, 1, 17):
        shutil.copytree(assets["model_dir"], root / f"global_step_{step}/actor")
    config = {**assets["config"], "base_model": str(assets["model_dir"]),
              "checkpoint_roots": [{"root": str(root), "arm": "easy_only", "seed": 42}]}
    inventory = discover(config)
    base = next(state for state in inventory["states"] if state["kind"] == "base")
    zero = next(state for state in inventory["states"] if state["kind"] == "rl" and state["trainer_step"] == 0)
    assert zero["model_fingerprint"] == base["model_fingerprint"]
    assert zero["key"] != base["key"] and zero["seed"] == 42
    assert inventory["coverage"][0]["discovered_steps"] == [0, 1, 17]
    verify_inventory(inventory)


def test_matching_cache_and_hf_are_checked_by_weight_identity(assets):
    root = assets["root"] / "checkpoints"
    model = root / "global_step_7/actor"
    shutil.copytree(assets["model_dir"], model)
    cache = cached(assets, assets["root"] / "cache", "easy_only", 7, fingerprint=model_fingerprint(model))
    config = {**assets["config"], "cache_roots": [str(cache)],
              "checkpoint_roots": [{"root": str(root), "arm": "easy_only", "seed": 42}]}
    inventory = discover(config)
    assert inventory["states"][0]["association"] == "verified_model_fingerprint"
    with (model / "model.safetensors").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="fingerprint conflict"):
        discover(config)


def test_actual_hf_extraction_and_hash_verified_resume(assets):
    config = {**assets["config"], "base_model": str(assets["model_dir"])}
    state = discover(config)["states"][0]
    kwargs = {"bank": config["bank"], "dictionary": config["dictionary"],
              "output_root": assets["root"] / "prepared", "max_length": 32}
    result = prepare_state(state, **kwargs)
    cache = ActivationCache(result)
    assert cache.manifest["state"]["model_fingerprint"] == model_fingerprint(assets["model_dir"])
    assert len(cache.index) == len(assets["rows"])
    assert prepare_state(state, **kwargs) == result
    assert prepare_state(state, **kwargs, device="cuda:7") == result
    report = json.loads((assets["root"] / "prepared" / state["key"] / "preparation.json").read_text())
    assert report["execution_device"] == "cpu" and "device" not in report
    with pytest.raises(ValueError, match="different inputs/options"):
        prepare_state(state, **kwargs, dtype="bfloat16")
    with pytest.raises(ValueError, match="different inputs/options"):
        prepare_state(state, **{**kwargs, "max_length": 64})
    (assets["root"] / "prepared" / state["key"] / "preparation.json").unlink()
    with pytest.raises(FileExistsError, match="partial preparation"):
        prepare_state(state, **kwargs)


def fsdp_checkpoint(assets, *, dtensor=False):
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
    from torch.distributed.tensor.placement_types import Shard

    root = assets["root"] / "fsdp"
    path = root / "global_step_13/actor"
    path.mkdir(parents=True)
    assets["model"].config.save_pretrained(path / "huggingface")
    write_json(path / "fsdp_config.json", {"world_size": 2})
    mesh = DeviceMesh("xla", torch.tensor([0, 1]), mesh_dim_names=("fsdp",), _init_backend=False)
    for rank in range(2):
        state = {}
        for name, tensor in assets["model"].state_dict().items():
            piece = tensor.chunk(2, dim=0)[rank].clone()
            if dtensor:
                spec = DTensorSpec(mesh, (Shard(0),), tensor_meta=TensorMeta(tensor.shape, tensor.stride(), tensor.dtype))
                piece = DTensor(piece, spec, requires_grad=False)
            state[name] = piece
        torch.save(state, path / f"model_world_size_2_rank_{rank}.pt")
    return root, path


@pytest.mark.parametrize("dtensor", [False, True])
def test_safe_fsdp_merge_and_real_extraction_match_hf(assets, dtensor):
    from safetensors.torch import load_file

    root, path = fsdp_checkpoint(assets, dtensor=dtensor)
    config = {**assets["config"], "checkpoint_roots": [{"root": str(root), "arm": "easy_only", "seed": 42}]}
    inventory = discover(config)
    state = inventory["states"][0]
    assert state["format"] == "fsdp" and state["trainer_step"] == 13
    result = prepare_state(state, config["bank"], config["dictionary"], assets["root"] / "prepared", max_length=32)
    merged = load_file(str(assets["root"] / "prepared" / state["key"] / "model/model.safetensors"))
    for key, value in assets["model"].state_dict().items():
        assert torch.equal(merged[key], value)
    assert ActivationCache(result).manifest["state"]["source_fingerprint"] == state["source_fingerprint"]
    assert prepare_state(state, config["bank"], config["dictionary"], assets["root"] / "prepared", max_length=32) == result
    verify_inventory(inventory)
    checkpoint = path / "model_world_size_2_rank_0.pt"
    with checkpoint.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checkpoint identity changed"):
        verify_inventory(inventory)


def test_unverified_fsdp_and_cache_association_is_reported(assets):
    root, _ = fsdp_checkpoint(assets)
    cache = cached(assets, assets["root"] / "cache", "easy_only", 13)
    inventory = discover({**assets["config"], "cache_roots": [str(cache)],
                          "checkpoint_roots": [{"root": str(root), "arm": "easy_only", "seed": 42}]})
    assert inventory["states"][0]["cache"] == str(cache)
    assert inventory["states"][0]["model"] is None
    assert inventory["unmatched"][0]["reason"] == "unverified_checkpoint_cache_association"


class UnsupportedObject:
    pass


def test_restricted_loader_rejects_arbitrary_python_objects(tmp_path):
    path = tmp_path / "unknown.pt"
    torch.save({"x": UnsupportedObject()}, path)
    with pytest.raises(Exception, match="Weights only load failed"):
        _restricted_shard(path)


def test_replicated_parameter_disagreement_and_bad_shapes_are_rejected():
    with pytest.raises(ValueError, match="disagree in dtype"):
        _merge_parameter([torch.ones(2), torch.ones(2, dtype=torch.bfloat16)], (4,))
    with pytest.raises(ValueError, match="replicated plain-tensor"):
        _merge_parameter([torch.ones(4), torch.zeros(4)], (4,))
    with pytest.raises(ValueError, match="invalid shape"):
        _merge_parameter([torch.ones(3), torch.ones(3)], (5,))


def test_ddp_fsdp_dtensor_mesh_and_replica_validation():
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
    from torch.distributed.tensor.placement_types import Replicate, Shard

    full = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    mesh = DeviceMesh("xla", torch.tensor([[0, 2], [1, 3]]),
                      mesh_dim_names=("ddp", "fsdp"), _init_backend=False)
    spec = DTensorSpec(mesh, (Replicate(), Shard(0)),
                       tensor_meta=TensorMeta(full.shape, full.stride(), full.dtype))
    values = [DTensor(full[:2].clone(), spec, requires_grad=False),
              DTensor(full[:2].clone(), spec, requires_grad=False),
              DTensor(full[2:].clone(), spec, requires_grad=False),
              DTensor(full[2:].clone(), spec, requires_grad=False)]
    assert torch.equal(_merge_parameter(values, full.shape), full)
    values[1]._local_tensor.add_(1)
    with pytest.raises(ValueError, match="DDP model replicas disagree"):
        _merge_parameter(values, full.shape)


def test_preparation_output_must_not_overlap_frozen_assets(assets):
    config = {**assets["config"], "base_model": str(assets["model_dir"])}
    state = discover(config)["states"][0]
    with pytest.raises(ValueError, match="overlaps a frozen input"):
        prepare_state(state, config["bank"], config["dictionary"], assets["model_dir"])


def test_output_symlink_and_hf_index_traversal_are_rejected(assets):
    config = {**assets["config"], "base_model": str(assets["model_dir"])}
    state = discover(config)["states"][0]
    root = assets["root"] / "prepared"
    root.mkdir()
    (root / state["key"]).symlink_to(assets["root"] / "outside", target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        prepare_state(state, config["bank"], config["dictionary"], root)
    index = assets["model_dir"] / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"x": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="escapes"):
        checkpoint_format(assets["model_dir"])


def test_existing_cache_resume_does_not_need_a_model(assets):
    cache = cached(assets, assets["root"] / "cache", "easy_only", 41)
    config = {**assets["config"], "cache_roots": [str(cache)]}
    state = discover(config)["states"][0]
    assert prepare_state(state, config["bank"], config["dictionary"], assets["root"] / "unused") == str(cache)
    altered = copy.deepcopy(state)
    altered["trainer_step"] = 42
    with pytest.raises(ValueError, match="state key"):
        prepare_state(altered, config["bank"], config["dictionary"], assets["root"] / "unused")
