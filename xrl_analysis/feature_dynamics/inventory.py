"""Discover every auditable SAE cache/checkpoint without assuming a step grid."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.sae.data import ActivationCache, digest, load_bank, within
from xrl_analysis.sae.dictionary import load_dictionary
from xrl_analysis.sae.model_io import model_fingerprint


def _json(path):
    def reject(value):
        raise ValueError(f"non-finite JSON constant: {value}")

    value = json.loads(Path(path).read_text(), parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError(f"asset descriptor must be a JSON object: {path}")
    return value


def _path(value, base_dir):
    if not isinstance(value, str) or not value:
        raise ValueError("asset path must be a nonempty string")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(base_dir) / path).resolve()


def state_coordinates(state):
    kind, arm, seed, step = (state.get(k) for k in ("kind", "arm", "seed", "trainer_step"))
    if kind not in ("base", "rl") or not isinstance(arm, str) or not arm:
        raise ValueError("state needs explicit kind and arm; directory names are not provenance")
    if type(step) is not int or step < 0 or (kind == "base" and step != 0):
        raise ValueError("state trainer_step must be a nonnegative integer (base=0)")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("state seed must be a nonnegative integer or null for base")
    if kind == "rl" and seed is None:
        raise ValueError("RL state needs an explicit training seed")
    # A shared base is independent of training arm/seed; still preserve its recorded metadata.
    return ("base", "base", None, 0) if kind == "base" else (kind, arm, seed, step)


def state_key(state):
    return "state-" + canonical_fingerprint(state_coordinates(state))[:24]


def checkpoint_format(path):
    """Return complete safe format and provenance, or a specific incomplete reason."""
    path = Path(path).resolve()
    index = path / "model.safetensors.index.json"
    single = path / "model.safetensors"
    if (path / "config.json").is_file() and (index.is_file() or single.is_file()):
        # COSEC: configuration/weights reached through an asset cannot redirect reads outside it.
        for file in [*path.glob("*.json"), *path.glob("*.safetensors")]:
            within(path, file.name)
        if index.is_file():
            mapping = _json(index).get("weight_map")
            if not isinstance(mapping, dict) or not mapping or not all(
                    isinstance(k, str) and isinstance(v, str) and v.endswith(".safetensors")
                    for k, v in mapping.items()):
                raise ValueError(f"invalid HF safetensors index: {index}")
            if any(not within(path, name).is_file() for name in set(mapping.values())):
                return None, {"reason": "missing_hf_weight_shards"}
        return "hf", {"model_fingerprint": model_fingerprint(path)}
    fsdp = within(path, "fsdp_config.json")
    if fsdp.is_file():
        world = _json(fsdp).get("world_size")
        if type(world) is not int or world < 1:
            raise ValueError(f"invalid FSDP world_size: {fsdp}")
        names = [f"model_world_size_{world}_rank_{rank}.pt" for rank in range(world)]
        missing = [name for name in names if not within(path, name).is_file()]
        if missing:
            return None, {"reason": "missing_fsdp_weight_shards", "missing": missing}
        metadata = within(path, "huggingface")
        if not (metadata / "config.json").is_file():
            return None, {"reason": "missing_fsdp_hf_config"}
        provenance = {name: digest(within(path, name)) for name in ["fsdp_config.json", *names]}
        provenance.update({str(p.relative_to(path)): digest(within(path, p.relative_to(path)))
                           for p in sorted(metadata.glob("*.json"))})
        return "fsdp", {"source_fingerprint": canonical_fingerprint(provenance),
                        "source_files": provenance, "world_size": world}
    return None, {"reason": "no_complete_safetensors_or_fsdp_weights"}


def validate_cache(cache, records, dictionary):
    """Validate full frozen-text alignment, not only the bank name in a manifest."""
    m = cache.manifest
    if ({r["bank_id"] for r in records} != {dictionary.metadata["bank_id"]} or
            m.get("bank_id") != dictionary.metadata["bank_id"] or
            m.get("hook") != dictionary.metadata["hook"] or
            m.get("activation_dim") != dictionary.W_enc.shape[0]):
        raise ValueError("cache bank, hook or activation width differs from frozen dictionary")
    keys = ("response_id", "sample_id", "family_id", "split", "difficulty_initial", "token_hash",
            "activation_positions", "activation_segments")
    expected = {r["response_id"]: {k: r[k] for k in keys} for r in records}
    observed = {r["response_id"]: {k: r[k] for k in keys} for r in cache.index}
    if observed != expected:
        raise ValueError("cache did not read every frozen response and token position")
    if any(row["count"] != len(row["activation_positions"]) or len(cache.read(row)) != row["count"]
           for row in cache.index):
        raise ValueError("cache slice does not match its frozen token-position count")
    state = m.get("state", {})
    state_coordinates(state)
    if not isinstance(state.get("model_fingerprint"), str) or not state["model_fingerprint"]:
        raise ValueError("cache needs an explicit model_fingerprint")
    if state.get("state_id", m["state_id"]) != m["state_id"]:
        raise ValueError("cache state_id disagrees with its state metadata")
    return cache


def _attach(states, candidate, unmatched):
    coordinate = state_coordinates(candidate)
    old = states.get(coordinate)
    if old is None:
        states[coordinate] = candidate
        return
    if candidate.get("cache") and old.get("cache"):
        if candidate["cache_id"] != old["cache_id"]:
            raise ValueError(f"conflicting activation caches at {coordinate}")
        old.setdefault("cache_aliases", []).append(candidate["cache"])
        return
    if candidate.get("model") and old.get("model"):
        identity = "model_fingerprint" if candidate["format"] == "hf" else "source_fingerprint"
        # A cache already linked to its checkpoint keeps format="cache"; the checkpoint
        # format lives in model_format (same convention as verify_inventory).
        old_format = old.get("model_format", old["format"])
        if candidate["format"] != old_format or candidate.get(identity) != old.get(identity):
            raise ValueError(f"conflicting checkpoints at {coordinate}")
        old.setdefault("model_aliases", []).append(candidate["model"])
        return
    cached, model = (old, candidate) if old.get("cache") else (candidate, old)
    if model["format"] == "hf":
        if cached["model_fingerprint"] != model["model_fingerprint"]:
            raise ValueError(f"cache/model fingerprint conflict at {coordinate}")
        cached.update(model=model["model"], model_format="hf", association="verified_model_fingerprint")
    elif cached.get("source_fingerprint") == model["source_fingerprint"]:
        cached.update(model=model["model"], model_format="fsdp", association="verified_source_fingerprint",
                      source_files=model["source_files"], world_size=model["world_size"])
    else:
        # There is no mathematical identity between an HF hash and an FSDP-file hash.
        # A coordinate match alone must not silently manufacture that association.
        unmatched.append({"reason": "unverified_checkpoint_cache_association", "key": cached["key"],
                          "cache": cached["cache"], "model": model["model"],
                          "source_fingerprint": model["source_fingerprint"]})
    states[coordinate] = cached


def coverage(states, contrasts):
    groups = defaultdict(list)
    for state in states:
        if state["kind"] == "rl":
            groups[state["arm"], state["seed"]].append(state)
    rows = [{"arm": arm, "seed": seed,
             "discovered_steps": sorted(s["trainer_step"] for s in values),
             "cached_steps": sorted(s["trainer_step"] for s in values if s.get("cache")),
             "needs_extraction_steps": sorted(s["trainer_step"] for s in values if not s.get("cache"))}
            for (arm, seed), values in sorted(groups.items())]
    unmatched = []
    for contrast in contrasts:
        if not isinstance(contrast, dict) or not all(isinstance(contrast.get(k), str) and contrast[k]
                                                   for k in ("id", "left", "right")):
            raise ValueError("contrasts need explicit id, left arm and right arm")
        for seed in sorted({seed for arm, seed in groups if arm in (contrast["left"], contrast["right"])}):
            left = {s["trainer_step"] for s in groups.get((contrast["left"], seed), [])}
            right = {s["trainer_step"] for s in groups.get((contrast["right"], seed), [])}
            unmatched.append({"contrast": contrast["id"], "seed": seed, "paired_steps": sorted(left & right),
                              "left_only_steps": sorted(left - right), "right_only_steps": sorted(right - left),
                              "policy": "retain all arm trajectories; matched contrasts only at exact shared steps"})
    return rows, unmatched


def discover(config, base_dir="."):
    """Inventory all complete assets under explicitly selected roots, including dense seed42 grids."""
    bank_path, dictionary_path = (_path(config[k], base_dir) for k in ("bank", "dictionary"))
    records, bank = load_bank(bank_path)
    dictionary = load_dictionary(dictionary_path)
    if bank["bank_id"] != dictionary.metadata["bank_id"]:
        raise ValueError("bank and dictionary identity mismatch")
    seeds = config.get("seeds")
    if seeds is not None and (not isinstance(seeds, list) or not seeds or
                              any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must be a nonempty list of unique nonnegative integers")
    states, excluded, unmatched, scanned = {}, [], [], set()
    for value in config.get("cache_roots", []):
        root = _path(value, base_dir)
        if not root.is_dir():
            raise ValueError(f"cache root does not exist: {root}")
        for index_path in sorted(root.rglob("index.jsonl")):
            if not (index_path.parent / "manifest.json").exists():
                excluded.append({"path": str(index_path.parent), "reason": "incomplete_cache_missing_manifest"})
        for manifest in sorted(root.rglob("manifest.json")):
            resolved = manifest.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError("cache manifest symlink escapes selected root")
            if resolved in scanned:
                continue
            scanned.add(resolved)
            m = _json(manifest)
            # Readout manifests (reduction.reduce_cache) also carry cache_id/bank_id but
            # are not activation caches; only index/shards mark a real cache.
            is_cache = "readout_id" not in m and (
                "cache_id" in m or "shards" in m or (manifest.parent / "index.jsonl").exists())
            if not is_cache:
                excluded.append({"path": str(manifest.parent), "reason": "not_an_activation_cache"})
                continue
            if not all(isinstance(m.get(k), str) and m[k] for k in ("bank_id", "hook")):
                raise ValueError(f"activation cache manifest is missing bank/hook identity: {manifest}")
            if m.get("bank_id") != bank["bank_id"] or m.get("hook") != dictionary.metadata["hook"]:
                excluded.append({"path": str(manifest.parent), "reason": "different_bank_or_hook",
                                 "bank_id": m.get("bank_id"), "hook": m.get("hook")})
                continue
            state = dict(m.get("state", {}))
            state_coordinates(state)
            if state["kind"] == "rl" and seeds is not None and state["seed"] not in seeds:
                excluded.append({"path": str(manifest.parent), "reason": "training_seed_not_selected", "seed": state["seed"]})
                continue
            cache = validate_cache(ActivationCache(manifest.parent), records, dictionary)
            state.update(key=state_key(state), cache=str(cache.root), cache_id=m["cache_id"], model=None,
                         format="cache", state_id=m["state_id"], extraction_dtype=m.get("dtype"))
            _attach(states, state, unmatched)
    for spec in config.get("checkpoint_roots", []):
        if not isinstance(spec, dict) or set(spec) - {"root", "arm", "seed", "pattern"}:
            raise ValueError("checkpoint root needs root, arm, seed and optional pattern")
        if seeds is not None and spec["seed"] not in seeds:
            excluded.append({"path": str(_path(spec["root"], base_dir)), "reason": "training_seed_not_selected",
                             "seed": spec["seed"]})
            continue
        root = _path(spec["root"], base_dir)
        if not root.is_dir():
            raise ValueError(f"checkpoint root does not exist: {root}")
        pattern = spec.get("pattern", "global_step_*/actor")
        # COSEC: discovery is confined to the selected root, including through symlinks.
        if not isinstance(pattern, str) or Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise ValueError("checkpoint pattern must stay inside its root")
        candidates = sorted(root.glob(pattern))
        if not candidates:
            excluded.append({"path": str(root), "reason": "no_checkpoint_paths_matched", "pattern": pattern})
        for path in candidates:
            path = path.resolve()
            if not path.is_relative_to(root):
                raise ValueError("checkpoint path escapes selected root")
            parts = [re.fullmatch(r"global_step_([0-9]+)", part) for part in path.relative_to(root).parts]
            steps = [int(match.group(1)) for match in parts if match]
            if len(steps) != 1:
                raise ValueError(f"checkpoint path needs exactly one global_step_<integer>: {path}")
            state = {"kind": "rl", "arm": spec["arm"], "seed": spec["seed"], "trainer_step": steps[0]}
            state.update(key=state_key(state), model=str(path), cache=None, extraction_dtype=None)
            fmt, details = checkpoint_format(path)
            if fmt is None:
                excluded.append({"path": str(path), **state, **details})
                continue
            state.update(format=fmt, state_id=state["key"], **details)
            _attach(states, state, unmatched)
    if config.get("base_model"):
        model = _path(config["base_model"], base_dir)
        fmt, details = checkpoint_format(model)
        if fmt != "hf":
            raise ValueError("base_model must be a complete local HF safetensors checkpoint")
        state = {"kind": "base", "arm": "base", "seed": None, "trainer_step": 0}
        state.update(key=state_key(state), state_id="base", model=str(model), cache=None, format=fmt,
                     extraction_dtype=None, **details)
        _attach(states, state, unmatched)
    output = sorted(states.values(), key=lambda s: (s["kind"] != "base", s["arm"],
                                                   -1 if s["seed"] is None else s["seed"], s["trainer_step"]))
    if not output:
        raise ValueError("no compatible complete activation cache or checkpoint was discovered")
    rows, pairing = coverage(output, config.get("contrasts", []))
    return {"schema_version": 1, "bank": str(bank_path), "dictionary": str(dictionary_path),
            "bank_id": bank["bank_id"], "dictionary_id": dictionary.metadata["dictionary_id"],
            "states": output, "coverage": rows, "unmatched": unmatched, "pairing": pairing, "excluded": excluded,
            "checkpoint_policy": "all discovered steps; no hard-coded grid or intersection-only filtering"}


def verify_inventory(inventory):
    """Revalidate selected immutable assets without recursively hashing unrelated root contents."""
    records, bank = load_bank(inventory["bank"])
    dictionary = load_dictionary(inventory["dictionary"])
    if bank["bank_id"] != inventory["bank_id"] or dictionary.metadata["dictionary_id"] != inventory["dictionary_id"]:
        raise ValueError("frozen bank or dictionary identity changed")
    seen = set()
    for state in inventory["states"]:
        if state["key"] != state_key(state) or state["key"] in seen:
            raise ValueError("invalid or duplicate inventory state key")
        seen.add(state["key"])
        if state.get("cache"):
            cache = validate_cache(ActivationCache(state["cache"]), records, dictionary)
            if (cache.manifest["cache_id"] != state["cache_id"] or
                    cache.manifest["state"]["model_fingerprint"] != state["model_fingerprint"] or
                    state_coordinates(cache.manifest["state"]) != state_coordinates(state)):
                raise ValueError("frozen activation cache identity changed")
        if state.get("model"):
            fmt, details = checkpoint_format(state["model"])
            expected = state.get("model_format", state["format"])
            key = "model_fingerprint" if expected == "hf" else "source_fingerprint"
            if fmt != expected or details.get(key) != state.get(key):
                raise ValueError("frozen checkpoint identity changed")
    return inventory
