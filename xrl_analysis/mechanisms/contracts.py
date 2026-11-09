"""Versioned, immutable contracts for complete prompt-rollout occurrences."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.output_dynamics import DIFFICULTY_ORDER, _read_jsonl, _write_jsonl_new
from xrl_analysis.sae.data import digest, write_json


def runtime_metadata():
    from importlib.metadata import PackageNotFoundError, version

    from xrl_analysis.third_party import REPO_ROOT
    versions = {}
    for name in ("torch", "transformers", "numpy", "safetensors", "math-verify"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    sources = {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    for relative in ("verl/trainer/ppo/core_algos.py", "verl/workers/actor/dp_actor.py", "verl/utils/reward_score/math_verify.py"):
        sources[relative] = digest(REPO_ROOT / relative)
    return {"packages": versions, "source_sha256": sources}


@dataclass(frozen=True)
class LossContract:
    group_size: int = 8
    temperature: float = 1.0
    advantage_epsilon: float = 1e-6
    norm_adv_by_std: bool = True
    clip_low: float = .2
    clip_high: float = .2
    dual_clip: float = 3.0
    kl_coefficient: float = .001
    kl_type: str = "low_var_kl"
    entropy_coefficient: float = 0.0
    loss_aggregation: str = "token-mean"
    micro_batch_size: int = 1
    accumulation: str = "verl-static"

    def __post_init__(self):
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError("group_size must be an integer >=2")
        if type(self.micro_batch_size) is not int or self.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be positive")
        for key in ("temperature", "advantage_epsilon", "dual_clip"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"invalid {key}")
        if self.dual_clip <= 1 or type(self.norm_adv_by_std) is not bool:
            raise ValueError("dual_clip must exceed 1; norm_adv_by_std must be boolean")
        for key in ("clip_low", "clip_high", "kl_coefficient", "entropy_coefficient"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"invalid {key}")
        if self.clip_low >= 1 or self.accumulation not in ("verl-static", "global-tokens"):
            raise ValueError("unsupported clipping/accumulation contract")
        if self.loss_aggregation not in ("token-mean", "seq-mean-token-mean", "seq-mean-token-sum"):
            raise ValueError("unsupported loss aggregation")
        if self.accumulation == "global-tokens" and self.loss_aggregation != "token-mean":
            raise ValueError("global-tokens requires token-mean")
        if self.kl_type not in ("kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3"):
            raise ValueError("unsupported KL estimator")

    @property
    def identifier(self):
        return canonical_fingerprint(asdict(self))


def group_advantages(rewards, contract):
    scores = torch.tensor(rewards, dtype=torch.float32)
    if len(scores) != contract.group_size or not torch.isfinite(scores).all():
        raise ValueError("need a complete group of finite rewards")
    centered = scores - scores.mean()
    return centered / (scores.std(correction=1) + contract.advantage_epsilon) if contract.norm_adv_by_std else centered


def validate_groups(rows, contract, *, bank=()):
    if not rows:
        raise ValueError("empty rollout records")
    excluded_ids = {r["sample_id"] for r in bank}
    excluded_families = {r["family_id"] for r in bank}
    excluded_prompts = {tuple(r["input_ids"][:r["response_start"]]) for r in bank}
    groups, seen, sample_signatures = defaultdict(list), set(), {}
    for row in rows:
        for field in ("sample_id", "family_id", "group_id", "trajectory_id", "tokenizer_id", "actor_id", "reference_id", "phase"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"missing string {field}")
        if row["trajectory_id"] in seen:
            raise ValueError("duplicate trajectory_id")
        seen.add(row["trajectory_id"])
        if row.get("difficulty_initial") not in DIFFICULTY_ORDER:
            raise ValueError("use the five frozen difficulty_layer labels")
        ids, start = row.get("input_ids"), row.get("response_start")
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("input_ids must be nonnegative integers")
        if type(start) is not int or not 1 <= start < len(ids):
            raise ValueError("response_start must leave a nonempty prompt and response")
        if (row["sample_id"] in excluded_ids or row["family_id"] in excluded_families or
                tuple(ids[:start]) in excluded_prompts):
            raise ValueError("training prompt overlaps the observation bank")
        signature = (row["family_id"], row["tokenizer_id"], row["difficulty_initial"], tuple(ids[:start]))
        if row["sample_id"] in sample_signatures and sample_signatures[row["sample_id"]] != signature:
            raise ValueError("sample identity changes between occurrences")
        sample_signatures[row["sample_id"]] = signature
        length = len(ids) - start
        for field in ("old_log_probs", "ref_log_probs", "advantages", "response_mask"):
            values = row.get(field)
            if not isinstance(values, list) or len(values) != length or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                raise ValueError(f"{field} must contain one finite value per response token")
        if any(v not in (0, 1) for v in row["response_mask"]) or not any(row["response_mask"]):
            raise ValueError("response_mask must be nonempty and binary")
        if any(v > 1e-5 for v in row["old_log_probs"] + row["ref_log_probs"]):
            raise ValueError("log probabilities must not be positive")
        if not isinstance(row.get("reward"), (int, float)) or not math.isfinite(row["reward"]):
            raise ValueError("finite reward required")
        if type(row.get("rollout_seed")) is not int or row["rollout_seed"] < 0:
            raise ValueError("rollout_seed is required")
        groups[row["group_id"]].append(row)
    for group in groups.values():
        if len(group) != contract.group_size:
            raise ValueError("incomplete rollout group; never drop individual completions")
        for field in ("sample_id", "family_id", "tokenizer_id", "difficulty_initial", "actor_id", "reference_id", "phase", "rollout_seed"):
            if len({r[field] for r in group}) != 1:
                raise ValueError(f"inconsistent {field} within group")
        if len({tuple(r["input_ids"][:r["response_start"]]) for r in group}) != 1:
            raise ValueError("a group must have exactly one prompt")
        expected = group_advantages([r["reward"] for r in group], contract)
        for row, value in zip(group, expected):
            actual = torch.tensor(row["advantages"])
            mask = torch.tensor(row["response_mask"]).bool()
            if not torch.allclose(actual[mask], value.expand_as(actual[mask]), atol=2e-5, rtol=2e-5):
                raise ValueError("saved advantages disagree with full-group outcome GRPO")
    if len({r["tokenizer_id"] for r in rows}) != 1:
        raise ValueError("multiple tokenizer contracts")
    if bank and {r["tokenizer_id"] for r in rows} != {r["tokenizer_id"] for r in bank}:
        raise ValueError("rollout and observation tokenizer contracts differ")
    return dict(groups)


def save_groups(directory, rows, contract, provenance):
    validate_groups(rows, contract)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    _write_jsonl_new(directory / "groups.jsonl", rows)
    manifest = {"schema_version": 1, "contract": asdict(contract), "contract_id": contract.identifier,
                "records_sha256": digest(directory / "groups.jsonl"), "provenance": provenance,
                "group_count": len({r["group_id"] for r in rows}), "runtime": runtime_metadata(), "complete": True}
    manifest["artifact_id"] = canonical_fingerprint(manifest)
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_groups(directory, *, bank=()):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if not manifest.get("complete") or canonical_fingerprint({k: v for k, v in manifest.items() if k != "artifact_id"}) != manifest["artifact_id"]:
        raise ValueError("modified group manifest")
    if digest(directory / "groups.jsonl") != manifest["records_sha256"]:
        raise ValueError("modified rollout records")
    contract = LossContract(**manifest["contract"])
    if manifest["contract_id"] != contract.identifier:
        raise ValueError("loss contract mismatch")
    rows = _read_jsonl(directory / "groups.jsonl")
    groups = validate_groups(rows, contract, bank=bank)
    if len(groups) != manifest["group_count"]:
        raise ValueError("group count mismatch")
    return groups, contract, manifest
