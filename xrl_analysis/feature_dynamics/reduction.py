"""Stream aligned activations into question-balanced, memory-mapped readouts."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from xrl_analysis.chapter5.artifacts import read_json, seal, verify
from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.sae.data import ActivationCache, digest, within, write_json


def observation_rows(bank, split, segment):
    rows = [r for r in bank if r["split"] == split and segment in r["activation_segments"]]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample_id"]].append(row)
    if not grouped:
        raise ValueError("no observations for the selected split and exact segment")
    questions = []
    for sample, responses in sorted(grouped.items()):
        contracts = {(r["family_id"], r["difficulty_initial"]) for r in responses}
        if len(contracts) != 1:
            raise ValueError("responses disagree on question family or difficulty")
        family, difficulty = next(iter(contracts))
        questions.append({"sample_id": sample, "family_id": family, "difficulty_initial": difficulty,
                          "responses": len(responses)})
    return rows, questions


def reduce_cache(cache_path, dictionary, bank, output, *, split="discovery", segment="response",
                 batch_size=512, device="cpu", expected_state=None):
    """No language-model forward; each response then each question receives equal weight.

    Writes two Q×F float32 NPY arrays. Only one encoded token batch and one
    question's float64 accumulators are held in memory. A final manifest is the
    completion marker; incomplete output is deliberately never overwritten.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    cache = ActivationCache(cache_path)
    if expected_state is not None:
        validate_source(cache.manifest, expected_state)
    if (cache.manifest["bank_id"] != dictionary.metadata["bank_id"]
            or cache.manifest["hook"] != dictionary.metadata["hook"]):
        raise ValueError("activation cache does not match the frozen dictionary")
    rows, questions = observation_rows(bank, split, segment)
    if {r["bank_id"] for r in bank} != {cache.manifest["bank_id"]}:
        raise ValueError("cache and observation bank differ")
    by_response = {r["response_id"]: r for r in cache.index}
    if set(by_response) != {r["response_id"] for r in bank}:
        raise ValueError("cache must contain the complete frozen bank")
    for row in bank:
        cached = by_response[row["response_id"]]
        for key in ("sample_id", "family_id", "split", "difficulty_initial", "token_hash", "activation_positions", "activation_segments"):
            if row[key] != cached[key]:
                raise ValueError(f"cache observation changed: {row['response_id']}/{key}")
    contract = {"schema_version": 1, "dictionary_id": dictionary.metadata["dictionary_id"],
                "cache_id": cache.manifest["cache_id"], "bank_id": cache.manifest["bank_id"],
                "state": cache.manifest["state"], "split": split, "segment": segment,
                "observation_id": canonical_fingerprint(rows), "questions": questions,
                "aggregation": "tokens/response, responses/question; no checkpoint-wise normalization"}
    output = Path(output).resolve()
    if (output / "manifest.json").exists():
        loaded = load_readout(output)
        if any(loaded["manifest"].get(k) != v for k, v in contract.items()):
            raise ValueError("completed readout has a different source or observation contract")
        return loaded["manifest"]
    output.mkdir(parents=True, exist_ok=False)
    width = len(dictionary.W_dec)
    arrays = {name: np.lib.format.open_memmap(within(output, name + ".npy"), mode="w+", dtype=np.float32,
                                             shape=(len(questions), width))
              for name in ("mean_activation", "firing_rate")}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample_id"]].append(row)
    with torch.inference_mode():
        for qi, question in enumerate(questions):
            activation, firing = np.zeros(width, dtype=np.float64), np.zeros(width, dtype=np.float64)
            responses = grouped[question["sample_id"]]
            for row in responses:
                raw = cache.read(by_response[row["response_id"]])
                indices = np.flatnonzero(np.asarray(row["activation_segments"]) == segment)
                one_activation, one_firing = np.zeros(width), np.zeros(width)
                for start in range(0, len(indices), batch_size):
                    h = torch.as_tensor(np.array(raw[indices[start:start + batch_size]], copy=True), device=device)
                    z = dictionary.encode(h)
                    if not bool(torch.isfinite(z).all()) or bool((z < 0).any()):
                        raise ValueError("SAE emitted invalid/nonnegative-feature readouts")
                    one_activation += z.double().sum(0).cpu().numpy()
                    one_firing += (z > 0).double().sum(0).cpu().numpy()
                activation += one_activation / len(indices)
                firing += one_firing / len(indices)
            arrays["mean_activation"][qi] = activation / len(responses)
            arrays["firing_rate"][qi] = firing / len(responses)
    for array in arrays.values():
        array.flush()
    files = {name: {"path": name + ".npy", "sha256": digest(output / (name + ".npy")),
                    "shape": list(array.shape)} for name, array in arrays.items()}
    manifest = seal({**contract, "files": files, "complete": True}, "readout_id")
    write_json(output / "manifest.json", manifest)
    return manifest


def validate_source(manifest, state):
    """Bind a cache/readout to its frozen source, not merely its step number."""
    if any(manifest["state"].get(k) != state.get(k) for k in ("kind", "arm", "seed", "trainer_step")):
        raise ValueError("readout belongs to a different checkpoint")
    if state.get("cache_id") and manifest.get("cache_id") != state["cache_id"]:
        raise ValueError("readout cache identity differs from frozen inventory")
    if state.get("model_fingerprint") and manifest["state"].get("model_fingerprint") != state["model_fingerprint"]:
        raise ValueError("readout model fingerprint differs from frozen inventory")
    if state.get("source_fingerprint") and manifest["state"].get("source_fingerprint") != state["source_fingerprint"]:
        raise ValueError("readout FSDP source fingerprint differs from frozen inventory")


def load_readout(path):
    path = Path(path).resolve()
    manifest = read_json(path / "manifest.json")
    verify(manifest, "readout_id")
    if not manifest.get("complete") or set(manifest["files"]) != {"mean_activation", "firing_rate"}:
        raise ValueError("incomplete question readout")
    arrays = {}
    for name, spec in manifest["files"].items():
        source = within(path, spec["path"])
        if digest(source) != spec["sha256"]:
            raise ValueError("question readout changed")
        array = np.load(source, mmap_mode="r", allow_pickle=False)
        if (array.dtype != np.float32 or list(array.shape) != spec["shape"] or array.ndim != 2
                or len(array) != len(manifest["questions"]) or not np.isfinite(array).all()
                or (array < 0).any() or (name == "firing_rate" and (array > 1).any())):
            raise ValueError("invalid question readout array")
        arrays[name] = array
    if arrays["mean_activation"].shape != arrays["firing_rate"].shape:
        raise ValueError("question readout shapes differ")
    return {"manifest": manifest, **arrays}
