"""Stable identities and fingerprints for RL analysis artifacts."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence


def _normalise(value: Any) -> Any:
    """Convert common scientific Python values into canonical JSON values."""

    if dataclasses.is_dataclass(value):
        return _normalise(dataclasses.asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    if isinstance(value, (set, frozenset)):
        normalised = [_normalise(item) for item in value]
        return sorted(normalised, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
    if isinstance(value, bytes):
        return {"__bytes_sha256__": hashlib.sha256(value).hexdigest()}
    if hasattr(value, "as_py"):
        return _normalise(value.as_py())
    if hasattr(value, "item"):
        try:
            return _normalise(value.item())
        except (TypeError, ValueError):
            pass
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported fingerprint value: {type(value)!r}")


def canonical_json(value: Any) -> str:
    """Serialize ``value`` deterministically for hashing and manifests."""

    return json.dumps(
        _normalise(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_fingerprint(value: Any, length: Optional[int] = None) -> str:
    """Return a SHA-256 fingerprint of a canonical JSON value."""

    digest = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    return digest if length is None else digest[:length]


def make_sample_id(
    data_source: str,
    source_index: Any,
    prompt: Any = None,
    environment_fingerprint: Optional[str] = None,
    namespace: str = "xrl",
) -> str:
    """Build a stable prompt/state ID independent of dataloader order."""

    payload = {
        "namespace": namespace,
        "data_source": str(data_source),
        "source_index": source_index,
        "prompt": prompt,
        "environment_fingerprint": environment_fingerprint,
    }
    return f"{namespace}:sample:{canonical_fingerprint(payload, length=24)}"


def make_trajectory_id(
    sample_id: str,
    global_step: int,
    rollout_index: int,
    exposure_index: Optional[int] = None,
    checkpoint_id: Optional[str] = None,
    rng_seed: Optional[int] = None,
    namespace: str = "xrl",
) -> str:
    """Build a stable identity for one sampled completion/trajectory."""

    payload = {
        "sample_id": str(sample_id),
        "global_step": int(global_step),
        "rollout_index": int(rollout_index),
        "exposure_index": exposure_index,
        "checkpoint_id": checkpoint_id,
        "rng_seed": rng_seed,
    }
    return f"{namespace}:trajectory:{canonical_fingerprint(payload, length=24)}"


def make_turn_id(trajectory_id: str, turn_index: int, namespace: str = "xrl") -> str:
    """Build a stable identity for a turn within an agent trajectory."""

    payload = {"trajectory_id": str(trajectory_id), "turn_index": int(turn_index)}
    return f"{namespace}:turn:{canonical_fingerprint(payload, length=24)}"


def interleaved_rollout_indices(prompt_count: int, rollout_count: int) -> list[int]:
    """Indices matching ``DataProto.repeat(..., interleave=True)``."""

    if prompt_count < 0:
        raise ValueError("prompt_count must be non-negative")
    if rollout_count < 1:
        raise ValueError("rollout_count must be positive")
    return [rollout_index for _ in range(prompt_count) for rollout_index in range(rollout_count)]


def make_trajectory_ids(
    sample_ids: Sequence[str],
    global_step: int,
    rollout_indices: Sequence[int],
    exposure_indices: Optional[Sequence[int]] = None,
    checkpoint_id: Optional[str] = None,
    rng_seeds: Optional[Iterable[Optional[int]]] = None,
) -> list[str]:
    """Vectorized :func:`make_trajectory_id` with strict length checks."""

    if len(sample_ids) != len(rollout_indices):
        raise ValueError("sample_ids and rollout_indices must have the same length")
    exposures = [None] * len(sample_ids) if exposure_indices is None else list(exposure_indices)
    if len(exposures) != len(sample_ids):
        raise ValueError("exposure_indices and sample_ids must have the same length")
    seeds = [None] * len(sample_ids) if rng_seeds is None else list(rng_seeds)
    if len(seeds) != len(sample_ids):
        raise ValueError("rng_seeds and sample_ids must have the same length")
    return [
        make_trajectory_id(
            sample_id=sample_id,
            global_step=global_step,
            rollout_index=rollout_index,
            exposure_index=exposure_index,
            checkpoint_id=checkpoint_id,
            rng_seed=seed,
        )
        for sample_id, rollout_index, exposure_index, seed in zip(
            sample_ids, rollout_indices, exposures, seeds
        )
    ]
