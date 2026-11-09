"""Frozen token banks and bounded, pickle-free activation caches."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from xrl_analysis.identity import canonical_fingerprint, canonical_json
from xrl_analysis.output_dynamics import DIFFICULTY_ORDER, _atomic_write_text_new, _read_jsonl

SPLITS = ("fit", "validation", "discovery", "confirmation")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    _atomic_write_text_new(Path(path), canonical_json(value) + "\n")


def within(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    # COSEC: manifest-controlled shard paths cannot escape the selected cache.
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"artifact path escapes its root: {relative}")
    return path


def freeze_bank(records, assignments, *, excluded_ids=(), max_positions=128, selection_seed=42):
    """Attach audited family/split assignments to already tokenized responses.

    Selection never uses correctness. The caller supplies family assignments;
    exact prompt-token equality is an additional leakage check, not a substitute
    for a near-duplicate audit against training and final evaluation sets.
    """
    if max_positions < 2:
        raise ValueError("max_positions must be >= 2")
    split_map = {}
    family_splits = {}
    for item in assignments:
        sample, family, split = (item.get(k) for k in ("sample_id", "family_id", "split"))
        if not all(isinstance(x, str) and x for x in (sample, family)) or split not in SPLITS:
            raise ValueError("each assignment needs sample_id, family_id and a valid split")
        if sample in split_map or (family in family_splits and family_splits[family] != split):
            raise ValueError("duplicate sample assignment or family spans splits")
        split_map[sample] = item
        family_splits[family] = split
    excluded = set(excluded_ids)
    output, seen, prompts, sample_contracts = [], set(), {}, {}
    for original in records:
        row = dict(original)
        sample = row.get("sample_id")
        if sample not in split_map or sample in excluded:
            raise ValueError(f"sample missing assignment or excluded: {sample}")
        for key in ("response_id", "tokenizer_id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"bank row needs {key}")
        ids, start = row.get("input_ids"), row.get("response_start")
        if (not isinstance(ids, list) or not ids or
                not all(type(i) is int and i >= 0 for i in ids) or
                type(start) is not int or not 1 <= start < len(ids)):
            raise ValueError("invalid unpadded input_ids / response_start")
        if row.get("attention_mask", [1] * len(ids)) != [1] * len(ids):
            raise ValueError("freeze-bank expects complete unpadded sequences")
        difficulty = row.get("difficulty_initial", row.get("difficulty_layer"))
        if difficulty not in DIFFICULTY_ORDER:
            raise ValueError("missing or invalid five-layer reference difficulty")
        assignment = split_map[sample]
        prompt_hash = canonical_fingerprint(ids[:start])
        contract = (prompt_hash, difficulty)
        if sample in sample_contracts and sample_contracts[sample] != contract:
            raise ValueError("responses of one sample disagree on prompt or difficulty")
        sample_contracts[sample] = contract
        if prompt_hash in prompts and prompts[prompt_hash] != assignment["split"]:
            raise ValueError("identical prompt tokens span splits")
        prompts[prompt_hash] = assignment["split"]
        token_hash = canonical_fingerprint(ids)
        if row["response_id"] in seen:
            raise ValueError("duplicate response_id")
        seen.add(row["response_id"])
        positions = list(range(start, len(ids)))
        positions.sort(key=lambda i: canonical_fingerprint([selection_seed, row["response_id"], i]))
        positions = sorted([start - 1, *positions[:max_positions - 1]])
        segments = row.get("token_segments", ["response"] * len(ids))
        if len(segments) != len(ids) or not all(s in ("prompt", "response", "reasoning", "answer", "format", "eos") for s in segments):
            raise ValueError("token_segments must align with input_ids and use documented segment names")
        row.update(family_id=assignment["family_id"], split=assignment["split"],
                   difficulty_initial=difficulty, attention_mask=[1] * len(ids),
                   activation_positions=positions,
                   activation_segments=["last_prompt" if i == start - 1 else segments[i] for i in positions],
                   token_hash=token_hash)
        row.pop("bank_id", None)
        output.append(row)
    if not output or {r["sample_id"] for r in output} != set(split_map):
        raise ValueError("bank is empty or some assigned samples have no responses")
    if len({r["tokenizer_id"] for r in output}) != 1:
        raise ValueError("all responses must use one tokenizer contract")
    output.sort(key=lambda r: (r["sample_id"], r["response_id"]))
    bank_id = canonical_fingerprint(output)
    for row in output:
        row["bank_id"] = bank_id
    return output, {"schema_version": 1, "bank_id": bank_id, "max_positions": max_positions,
                    "selection_seed": selection_seed, "sample_counts": dict(Counter(a["split"] for a in assignments)),
                    "response_count": len(output), "excluded_ids_hash": canonical_fingerprint(sorted(excluded)),
                    "family_rule": "caller-supplied families plus exact prompt-token leakage check"}


def load_bank(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    records = _read_jsonl(directory / "bank.jsonl")
    if {r["bank_id"] for r in records} != {manifest["bank_id"]}:
        raise ValueError("bank manifest mismatch")
    payload = [{k: v for k, v in r.items() if k != "bank_id"} for r in records]
    if canonical_fingerprint(payload) != manifest["bank_id"]:
        raise ValueError("frozen bank contents changed")
    return records, manifest


class CacheWriter:
    def __init__(self, directory, metadata, shard_rows=65536):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=False)
        self.metadata, self.shard_rows = metadata, shard_rows
        self.pending, self.count, self.index, self.shards = [], 0, [], []

    def add(self, row, activations):
        x = np.asarray(activations, dtype=np.float32)
        if x.ndim != 2 or len(x) != len(row["activation_positions"]) or not np.isfinite(x).all():
            raise ValueError("invalid activation tensor")
        if self.count and self.count + len(x) > self.shard_rows:
            self.flush()
        name = f"shard-{len(self.shards):05d}.npy"
        self.index.append({k: row[k] for k in ("response_id", "sample_id", "family_id", "split",
                                               "difficulty_initial", "token_hash", "activation_positions", "activation_segments")})
        self.index[-1].update(shard=name, offset=self.count, count=len(x))
        self.pending.append(x)
        self.count += len(x)

    def flush(self):
        if not self.pending:
            return
        name = f"shard-{len(self.shards):05d}.npy"
        array = np.concatenate(self.pending)
        with (self.root / name).open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
        self.shards.append({"path": name, "sha256": digest(self.root / name), "shape": list(array.shape)})
        self.pending, self.count = [], 0

    def finish(self):
        self.flush()
        if not self.index:
            raise ValueError("no activations extracted")
        _atomic_write_text_new(self.root / "index.jsonl", "".join(canonical_json(r) + "\n" for r in self.index))
        manifest = {**self.metadata, "schema_version": 1, "complete": True,
                    "index_hash": digest(self.root / "index.jsonl"), "shards": self.shards,
                    "activation_dim": self.shards[0]["shape"][1], "retained_positions": sum(s["shape"][0] for s in self.shards)}
        manifest["cache_id"] = canonical_fingerprint(manifest)
        write_json(self.root / "manifest.json", manifest)
        return manifest


class ActivationCache:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        m = self.manifest
        if not m.get("complete") or canonical_fingerprint({k: v for k, v in m.items() if k != "cache_id"}) != m["cache_id"]:
            raise ValueError("incomplete or modified cache manifest")
        if digest(self.root / "index.jsonl") != m["index_hash"]:
            raise ValueError("activation index changed")
        self.index = _read_jsonl(self.root / "index.jsonl")
        self.shards, self.open_shards = {}, OrderedDict()
        for shard in m["shards"]:
            path = within(self.root, shard["path"])
            if digest(path) != shard["sha256"]:
                raise ValueError("activation shard changed")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if list(array.shape) != shard["shape"] or array.dtype != np.float32:
                raise ValueError("activation shard shape/dtype mismatch")
            self.shards[shard["path"]] = path
        if len({r["response_id"] for r in self.index}) != len(self.index):
            raise ValueError("duplicate activation response IDs")

    def read(self, row):
        name = row["shard"]
        if name not in self.shards:
            raise ValueError("index refers to unlisted shard")
        if name not in self.open_shards:
            self.open_shards[name] = np.load(self.shards[name], mmap_mode="r", allow_pickle=False)
        self.open_shards.move_to_end(name)
        while len(self.open_shards) > 4:
            self.open_shards.popitem(last=False)
        start, count = row["offset"], row["count"]
        array = self.open_shards[name]
        if start < 0 or count < 1 or start + count > len(array):
            raise ValueError("invalid activation slice")
        return array[start:start + count]


def compatible(caches):
    if not caches:
        raise ValueError("at least one activation cache is required")
    contracts = {(c.manifest["bank_id"], c.manifest["hook"], c.manifest["activation_dim"]) for c in caches}
    if len(contracts) != 1:
        raise ValueError("caches differ in bank, hook or activation width")
    identities = [c.manifest["state_id"] for c in caches]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate state: base must be counted only once")
    reference = [{k: v for k, v in r.items() if k not in ("shard", "offset")} for r in caches[0].index]
    for cache in caches[1:]:
        index = [{k: v for k, v in r.items() if k not in ("shard", "offset")} for r in cache.index]
        if index != reference:
            raise ValueError("states did not read identical texts and token positions")


class BalancedStream:
    """Uniform state -> difficulty -> question -> response -> retained position."""
    def __init__(self, caches, split="fit", seed=42):
        compatible(caches)
        self.caches, self.rng = caches, np.random.default_rng(seed)
        self.tree = []
        for cache in caches:
            groups = defaultdict(lambda: defaultdict(list))
            for row in cache.index:
                if row["split"] == split:
                    groups[row["difficulty_initial"]][row["sample_id"]].append(row)
            if not groups:
                raise ValueError(f"cache has no {split} records")
            self.tree.append([[rows for _, rows in sorted(samples.items())] for _, samples in sorted(groups.items())])

    def batch(self, count):
        output = []
        for _ in range(count):
            state = int(self.rng.integers(len(self.caches)))
            layers = self.tree[state]
            samples = layers[int(self.rng.integers(len(layers)))]
            rows = samples[int(self.rng.integers(len(samples)))]
            row = rows[int(self.rng.integers(len(rows)))]
            output.append(self.caches[state].read(row)[int(self.rng.integers(row["count"]))])
        return np.stack(output).copy()
