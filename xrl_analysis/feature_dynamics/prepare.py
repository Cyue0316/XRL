"""Immutable cache preparation, including restricted-loading local FSDP exports."""

from __future__ import annotations

import gc
from pathlib import Path

import torch

from xrl_analysis.feature_dynamics.inventory import (
    _json,
    checkpoint_format,
    state_coordinates,
    state_key,
    validate_cache,
)
from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.sae.data import ActivationCache, load_bank, within, write_json
from xrl_analysis.sae.dictionary import load_dictionary
from xrl_analysis.sae.model_io import extract, local_model, model_fingerprint


def _restricted_shard(path):
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
    from torch.distributed.tensor.placement_types import Replicate, Shard

    # COSEC: fixed library classes only; never permit globals named by checkpoint contents,
    # never fall back to weights_only=False, and never load optimizer/RNG pickle files.
    allowed = [DTensor, DeviceMesh, DTensorSpec, TensorMeta, Shard, Replicate]
    with torch.serialization.safe_globals(allowed):
        values = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(values, dict) or not values or any(
            not isinstance(k, str) or type(v) not in (torch.Tensor, torch.nn.Parameter, DTensor)
            for k, v in values.items()):
        raise ValueError("FSDP model shard must contain named tensors only")
    return values


def _merge_parameter(values, expected_shape):
    from torch.distributed.tensor import DTensor

    if not values or len({value.dtype for value in values}) != 1 or any(
            value.layout != torch.strided for value in values):
        raise ValueError("FSDP parameter shards disagree in dtype or use an unsupported tensor layout")
    if all(isinstance(v, DTensor) for v in values):
        first = values[0]
        mesh = first.device_mesh.mesh.cpu()
        names = first.device_mesh.mesh_dim_names
        placements = first.placements
        if (mesh.ndim not in (1, 2) or mesh.numel() != len(values) or
                sorted(mesh.flatten().tolist()) != list(range(len(values))) or
                names not in (("fsdp",), ("ddp", "fsdp"), ("dp", "fsdp")) or
                len(placements) != mesh.ndim or
                (mesh.ndim == 2 and not placements[0].is_replicate())):
            raise ValueError("only explicit fsdp or replicated ddp×fsdp DTensor layouts are supported")
        placement = placements[-1]
        if not (placement.is_replicate() or placement.is_shard()):
            raise ValueError("partial or tensor-parallel placements are unsupported")
        locals_ = []
        for value in values:
            if (value.device_mesh.mesh_dim_names != names or value.placements != placements or
                    not torch.equal(value.device_mesh.mesh.cpu(), mesh) or tuple(value.shape) != tuple(expected_shape)):
                raise ValueError("DTensor shard metadata disagree")
            locals_.append(value._local_tensor.detach())
        rows = mesh.reshape(-1, mesh.shape[-1]).tolist()
        merged = []
        for ranks in rows:
            if placement.is_shard():
                dim = placement.dim
                if not 0 <= dim < len(expected_shape):
                    raise ValueError("invalid DTensor sharding dimension")
                merged.append(torch.cat([locals_[rank] for rank in ranks], dim=dim))
            else:
                if any(not torch.equal(locals_[ranks[0]], locals_[rank]) for rank in ranks[1:]):
                    raise ValueError("replicated DTensor parameters disagree")
                merged.append(locals_[ranks[0]].clone())
        if any(not torch.equal(merged[0], copy) for copy in merged[1:]):
            raise ValueError("DDP model replicas disagree")
        tensor = merged[0]
    elif any(isinstance(v, DTensor) for v in values):
        raise ValueError("mixed DTensor and plain-tensor sharding metadata")
    elif all(tuple(v.shape) == tuple(expected_shape) for v in values):
        if any(not torch.equal(values[0], value) for value in values[1:]):
            raise ValueError("replicated plain-tensor parameters disagree")
        tensor = values[0].detach().clone()
    elif expected_shape:
        # Legacy verl plain tensors use dim-0 FSDP shards. Exact expected HF shape
        # is required; no dimension guessing, padding removal or silent truncation.
        tensor = torch.cat([v.detach() for v in values], dim=0)
    else:
        raise ValueError("invalid scalar FSDP shards")
    if tuple(tensor.shape) != tuple(expected_shape) or not torch.isfinite(tensor).all():
        raise ValueError("merged parameter has invalid shape or non-finite values")
    return tensor.contiguous()


def merge_fsdp(source, output, *, expected_fingerprint=None):
    """Safely export model weights only; unsupported serialization/layout fails closed."""
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    source, output = Path(source).resolve(), Path(output).resolve()
    fmt, details = checkpoint_format(source)
    if fmt != "fsdp" or (expected_fingerprint is not None and details["source_fingerprint"] != expected_fingerprint):
        raise ValueError("FSDP source is incomplete or its frozen fingerprint changed")
    if output.exists():
        raise FileExistsError(f"refusing to replace merged model: {output}")
    config = AutoConfig.from_pretrained(source / "huggingface", local_files_only=True, trust_remote_code=False)
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    expected = {name: tensor.shape for name, tensor in skeleton.state_dict().items()}
    del skeleton
    world = details["world_size"]
    shards = [_restricted_shard(within(source, f"model_world_size_{world}_rank_{rank}.pt")) for rank in range(world)]
    if any(set(shard) != set(expected) for shard in shards):
        raise ValueError("FSDP parameter keys do not match the local HF architecture")
    merged = {name: _merge_parameter([shard.pop(name) for shard in shards], shape)
              for name, shape in expected.items()}
    if checkpoint_format(source)[1]["source_fingerprint"] != details["source_fingerprint"]:
        raise ValueError("FSDP weights changed during export")
    output.mkdir(parents=True, exist_ok=False)
    config.save_pretrained(output)
    save_file(merged, str(within(output, "model.safetensors")), metadata={"format": "pt"})
    return {"source_fingerprint": details["source_fingerprint"], "model_fingerprint": model_fingerprint(output),
            "format": "hf", "source_format": "fsdp", "restricted_weights_only": True}


def _identity(state, bank, dictionary, dtype, max_length):
    return {"schema_version": 1, "state_key": state["key"], "coordinates": list(state_coordinates(state)),
            "source_fingerprint": state.get("source_fingerprint"), "model_fingerprint": state.get("model_fingerprint"),
            "bank_id": bank["bank_id"], "dictionary_id": dictionary.metadata["dictionary_id"],
            "dtype": dtype, "max_length": max_length}


def prepare_state(inventory_state, bank, dictionary, output_root, device="cpu", dtype="float32", max_length=8192):
    """Return a verified existing/new cache; unfinished artifacts are never overwritten."""
    state = inventory_state
    if state.get("key") != state_key(state):
        raise ValueError("state key does not match its coordinates")
    if dtype not in ("float32", "bfloat16", "float16") or type(max_length) is not int or max_length < 2:
        raise ValueError("unsupported extraction dtype or max_length")
    bank_path, dictionary_path = Path(bank).resolve(), Path(dictionary).resolve()
    records, bank_manifest = load_bank(bank_path)
    dictionary = load_dictionary(dictionary_path)
    if bank_manifest["bank_id"] != dictionary.metadata["bank_id"]:
        raise ValueError("bank and dictionary identity mismatch")
    if state.get("cache"):
        cache = validate_cache(ActivationCache(state["cache"]), records, dictionary)
        if (cache.manifest["cache_id"] != state["cache_id"] or
                cache.manifest["state"]["model_fingerprint"] != state["model_fingerprint"] or
                state_coordinates(cache.manifest["state"]) != state_coordinates(state)):
            raise ValueError("existing cache identity differs from frozen inventory")
        return str(cache.root)
    if not state.get("model") or state["format"] not in ("hf", "fsdp"):
        raise ValueError("state has no supported model source for cache extraction")
    root = Path(output_root).resolve()
    output = within(root, state["key"])
    # COSEC: artifact preparation cannot modify a frozen model/bank/dictionary tree.
    for source in (bank_path, dictionary_path, Path(state["model"]).resolve()):
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("preparation output overlaps a frozen input asset")
    identity = _identity(state, bank_manifest, dictionary, dtype, max_length)
    identity["preparation_id"] = canonical_fingerprint(identity)
    marker = within(output, "preparation.json")
    if marker.is_file():
        report = _json(marker)
        if any(report.get(k) != v for k, v in identity.items()):
            raise ValueError("completed cache preparation used different inputs/options")
        cache = validate_cache(ActivationCache(within(output, "cache")), records, dictionary)
        if report.get("cache_id") != cache.manifest["cache_id"]:
            raise ValueError("prepared cache hash changed")
        if state["format"] == "fsdp" and model_fingerprint(within(output, "model")) != report["merged_model_fingerprint"]:
            raise ValueError("prepared HF model changed")
        fmt, source = checkpoint_format(state["model"])
        key = "source_fingerprint" if state["format"] == "fsdp" else "model_fingerprint"
        if fmt != state["format"] or source.get(key) != state.get(key):
            raise ValueError("checkpoint source changed after preparation")
        return str(cache.root)
    if output.exists():
        raise FileExistsError(f"partial preparation exists; inspect/move it before retrying: {output}")
    output.mkdir(parents=True, exist_ok=False)
    model_path = state["model"]
    merged = None
    if state["format"] == "fsdp":
        model_path = within(output, "model")
        merged = merge_fsdp(state["model"], model_path, expected_fingerprint=state["source_fingerprint"])
    fingerprint = model_fingerprint(model_path)
    if state["format"] == "hf" and fingerprint != state["model_fingerprint"]:
        raise ValueError("HF checkpoint changed after inventory discovery")
    model = local_model(model_path, device, dtype)
    model_state = {k: state[k] for k in ("kind", "arm", "seed", "trainer_step", "state_id")}
    model_state.update(model_fingerprint=fingerprint, source_fingerprint=state.get("source_fingerprint"))
    match = dictionary.metadata["hook"].removeprefix("model.layers.")
    if not match.isdecimal():
        raise ValueError("dictionary hook is not a supported decoder layer")
    cache_manifest = extract(model, records, within(output, "cache"), model_state, layer=int(match),
                             device=device, max_length=max_length)
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    validate_cache(ActivationCache(within(output, "cache")), records, dictionary)
    write_json(marker, {**identity, "execution_device": device, "cache_id": cache_manifest["cache_id"],
                        "merged_model_fingerprint": merged["model_fingerprint"] if merged else None})
    return str(within(output, "cache"))
