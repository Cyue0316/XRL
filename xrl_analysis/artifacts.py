"""Filesystem contract shared by XRL and third-party analysis tools."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from xrl_analysis.identity import canonical_fingerprint, canonical_json


ROLLOUT_ID_FIELDS = ("sample_id", "trajectory_id", "rollout_group_index", "rollout_index")
DIFFICULTY_FIELDS = (
    "difficulty",
    "difficulty_raw_success_rate",
    "difficulty_success_rate",
    "difficulty_rollout_variance_score",
    "mix_label",
    "mix_onset",
    "mix_side",
    "difficulty_layer",
)
ROLLOUT_ANALYSIS_FIELDS = ROLLOUT_ID_FIELDS + DIFFICULTY_FIELDS + (
    "data_source",
    "index",
)


@dataclass(frozen=True)
class ArtifactLayout:
    """Resolved output paths for one XRL analysis experiment."""

    root: Path

    @property
    def manifest_dir(self) -> Path:
        return self.root / "manifest"

    @property
    def rollouts_dir(self) -> Path:
        return self.root / "rollouts"

    @property
    def gradients_dir(self) -> Path:
        return self.root / "gradients"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def sae_dir(self) -> Path:
        return self.root / "representations" / "sae"

    @property
    def temporal_sae_dir(self) -> Path:
        return self.root / "representations" / "temporal_sae"

    @property
    def jlens_dir(self) -> Path:
        return self.root / "representations" / "jlens"

    @property
    def attribution_dir(self) -> Path:
        return self.root / "attribution"

    @property
    def one_sample_dir(self) -> Path:
        return self.root / "one_sample"

    @property
    def interventions_dir(self) -> Path:
        return self.root / "interventions"

    @property
    def run_manifest(self) -> Path:
        return self.manifest_dir / "run_manifest.json"

    def directories(self) -> tuple[Path, ...]:
        return (
            self.manifest_dir,
            self.rollouts_dir,
            self.gradients_dir,
            self.checkpoints_dir,
            self.sae_dir,
            self.temporal_sae_dir,
            self.jlens_dir,
            self.attribution_dir,
            self.one_sample_dir,
            self.interventions_dir,
        )

    def step_dir(self, kind: str, step: int) -> Path:
        allowed = {
            "rollouts": self.rollouts_dir,
            "gradients": self.gradients_dir,
            "checkpoints": self.checkpoints_dir,
        }
        if kind not in allowed:
            raise ValueError(f"Unsupported step artifact kind: {kind!r}")
        return allowed[kind] / f"step={int(step)}"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def initialize_artifacts(
    root: Path | str,
    experiment: str,
    config: Optional[Mapping[str, Any]] = None,
    overwrite_manifest: bool = False,
) -> ArtifactLayout:
    """Create the shared artifact tree and a reproducibility manifest."""

    layout = ArtifactLayout(Path(root).expanduser().resolve())
    for directory in layout.directories():
        directory.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": 1,
        "experiment": str(experiment),
        "config": dict(config or {}),
    }
    payload["manifest_fingerprint"] = canonical_fingerprint(payload)
    if layout.run_manifest.exists() and not overwrite_manifest:
        existing = json.loads(layout.run_manifest.read_text(encoding="utf-8"))
        # Compare in JSON-normalised form: tuples, Paths, etc. in the in-memory
        # config would otherwise never equal what was read back from disk.
        if existing != json.loads(canonical_json(payload)):
            raise FileExistsError(
                f"Manifest already exists with different content: {layout.run_manifest}"
            )
    else:
        _atomic_write_text(layout.run_manifest, canonical_json(payload) + "\n")
    return layout


def write_jsonl(path: Path | str, records: Iterable[Mapping[str, Any]]) -> None:
    """Atomically write JSONL records using the canonical JSON encoder."""

    destination = Path(path)
    text = "".join(canonical_json(dict(record)) + "\n" for record in records)
    _atomic_write_text(destination, text)


def write_parquet(path: Path | str, records: Iterable[Mapping[str, Any]]) -> None:
    """Atomically write records as Parquet without making pandas a CLI dependency."""

    import pandas as pd

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    frame = pd.DataFrame([dict(record) for record in records])
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, destination)


def batch_analysis_metadata(non_tensor_batch: Mapping[str, Any], count: int) -> dict[str, list[Any]]:
    """Extract stable IDs and difficulty fields from a DataProto-like batch."""

    metadata: dict[str, list[Any]] = {}
    for key in ROLLOUT_ANALYSIS_FIELDS:
        if key not in non_tensor_batch:
            continue
        values = non_tensor_batch[key]
        if len(values) != count:
            raise ValueError(f"analysis field {key!r} has {len(values)} values for batch size {count}")
        metadata[key] = [value.item() if hasattr(value, "item") else value for value in values]
    return metadata
