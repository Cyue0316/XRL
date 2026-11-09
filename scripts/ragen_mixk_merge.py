#!/usr/bin/env python3
"""Merge sharded RAGEN mix@k checkpoints into the full-run artifact set.

Sharded runs (selection.row_start / selection.row_count with a per-shard
RAGEN_SELECTION_OUTPUT) write one correct_counts.ckpt.npz per shard under
shard directories named shard_<start>_<stop>. This entry reassembles the
per-state counts exactly as a single full run would have produced them and
writes the standard mixk_1024 artifacts through the very same
write_mix_artifacts call used by ragen_mixk_selection.py.

The merge never touches trajectories: every mix label is a per-row function
of (num_correct, n_samples), so concatenating shard counts in
ragen_row_index order is identical to the single-run computation.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf, open_dict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ragen_mixk_selection import (  # noqa: E402
    _load_checkpoint,
    _save_checkpoint,
    _select_dataset,
    _selection_fingerprint,
    write_mix_artifacts,
)


SHARD_DIR_PATTERN = re.compile(r"^shard_(\d+)_(\d+)$")


def _with_row_range(config, row_start: int, row_count):
    """Copy of the config with a different selection row range."""

    ranged = OmegaConf.structured(config)
    with open_dict(ranged):
        ranged.selection.row_start = int(row_start)
        ranged.selection.row_count = row_count
        if "merger" in ranged:
            del ranged.merger
    return ranged


def _discover_shards(shard_root: Path, dataset_length: int):
    """Validate that shard_<start>_<stop> directories tile [0, length)."""

    shards = []
    for entry in sorted(shard_root.iterdir()):
        match = SHARD_DIR_PATTERN.match(entry.name)
        if not entry.is_dir() or match is None:
            continue
        shards.append((int(match.group(1)), int(match.group(2)), entry))
    if not shards:
        raise FileNotFoundError(f"no shard_<start>_<stop> directories under {shard_root}")

    covered = 0
    for start, stop, _ in shards:
        if start != covered:
            raise ValueError(
                f"shard ranges are not contiguous: expected start {covered}, got {start}"
            )
        if not 0 <= start < stop <= dataset_length:
            raise ValueError(f"shard range [{start}, {stop}) outside the dataset")
        covered = stop
    if covered != dataset_length:
        raise ValueError(
            f"shards cover {covered} rows but the dataset has {dataset_length}"
        )
    return shards


@hydra.main(
    version_base=None,
    config_path="../third_party/RAGEN/config",
    config_name="xrl_sokoban_mixk_selection",
)
def main(config) -> None:
    OmegaConf.resolve(config)
    n_samples = int(config.selection.n_samples)
    if n_samples != int(config.es_manager.val.group_size):
        raise ValueError("selection.n_samples must equal es_manager.val.group_size")

    shard_root = Path(hydra.utils.to_absolute_path(str(config.merger.shard_root)))
    output_path = Path(hydra.utils.to_absolute_path(str(config.merger.output_path)))
    checkpoint_name = str(config.selection.checkpoint_name)

    # One dataset selection for the full range: the merge target. Its seeds
    # must equal what every shard used, checked below, so the merged counts
    # line up row-for-row with this dataset.
    full_config = _with_row_range(config, 0, None)
    dataset, seeds = _select_dataset(full_config)
    dataset_length = len(dataset)
    fingerprint = _selection_fingerprint(full_config, seeds)

    shards = _discover_shards(shard_root, dataset_length)
    correct_counts = np.full(dataset_length, -1, dtype=np.int32)
    initial_state_hashes = np.full(dataset_length, "", dtype="<U64")

    for start, stop, shard_dir in shards:
        row_count = stop - start
        shard_config = _with_row_range(config, start, row_count)
        _, shard_seeds = _select_dataset(shard_config)
        if not np.array_equal(shard_seeds, seeds[start:stop]):
            raise ValueError(f"shard {shard_dir.name} seeds disagree with the full range")

        counts, hashes, next_row = _load_checkpoint(
            shard_dir / checkpoint_name,
            row_count,
            n_samples,
            shard_seeds,
            _selection_fingerprint(shard_config, shard_seeds),
        )
        # _load_checkpoint already matched the fingerprint, seeds, n_samples,
        # and dataset size; it leaves completion to the caller.
        if next_row != row_count or np.any(counts < 0):
            raise RuntimeError(
                f"shard {shard_dir.name} is unfinished: {next_row}/{row_count} rows done"
                "; rerun its selection command to resume from its checkpoint"
            )
        correct_counts[start:stop] = counts
        initial_state_hashes[start:stop] = hashes
        print(f"merged {shard_dir.name}: {row_count} rows")

    if np.any(correct_counts < 0):
        raise RuntimeError("merge completed with unfinished rows")

    output_path.mkdir(parents=True, exist_ok=True)
    _save_checkpoint(
        output_path / checkpoint_name,
        correct_counts,
        initial_state_hashes,
        dataset_length,
        n_samples,
        seeds,
        fingerprint,
    )
    write_mix_artifacts(
        dataset,
        correct_counts,
        initial_state_hashes,
        n_samples,
        output_path,
        config,
        fingerprint,
    )
    print(f"merged {dataset_length} states from {shard_root} into {output_path}")


if __name__ == "__main__":
    main()
