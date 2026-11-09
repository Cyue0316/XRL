#!/usr/bin/env python3
"""Build the raw inputs for the EXP-004a GRPO instrumentation run.

Inputs
------
* ``mix_difficulty.parquet`` (from EXP-001b) — full GSM8K train with mix@k
  difficulty columns. Kept as the training distribution unchanged (natural arm).
* ``datasets/gsm8k/test.parquet`` — official GSM8K test split.

Outputs  (written next to the mixk data on /mnt, never into the repo)
---------------------------------------------------------------------
``<dst>/train.parquet``        mix_difficulty.parquet + ``difficulty_layer``
                               (5-layer bucketing from Plan §2, derived from
                               ``difficulty_raw_success_rate``).
``<dst>/val_subset.parquet``   first ``VAL_ROWS`` rows of GSM8K test. A light
                               held-out accuracy subset for the natural run.
                               This is NOT the fixed difficulty probe (probe is
                               deferred to EXP-004 proper).
``<dst>/_data_manifest.json``  provenance, row counts, per-layer distribution.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

MNT_ROOT = Path("/mnt/amedelastic-et117-aidc/common/binzhou.cy")
MIXK = MNT_ROOT / "dataset/gsm8k/Qwen2.5-Math-1.5B_mixk/mix_difficulty.parquet"
TEST = Path("/ossfs/workspace/XRL/datasets/gsm8k/test.parquet")
DST = MNT_ROOT / "dataset/gsm8k/EXP-004a"
VAL_ROWS = 128
SEED = 42
P0_COL = "difficulty_raw_success_rate"

LAYER_BOUNDARIES = [
    # (include_lower, upper, label) -> intractable is exactly 0, easy is >= 0.8
    (0.0, 0.0, "intractable"),
    (0.0, 0.2, "hard"),
    (0.2, 0.5, "frontier-hard"),
    (0.5, 0.8, "frontier-easy"),
    (0.8, 1.01, "easy"),
]


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write parquet, staging locally first.

    pyarrow's own file writer hits ``errno 5`` on this OSSFS mount when writing
    non-empty bytes, while plain buffered IO works. Stage with pyarrow on the
    local filesystem and copy via ``shutil.copyfile``. 2026-09-03 infra:
    Alluxio-FUSE commits bytes only on rename, so copy to a sibling tmp then
    ``os.replace`` (a copy straight to the final path can leave 0 bytes).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        staging = Path(td) / path.name
        df.to_parquet(staging)
        tmp = Path(str(path) + ".fuse_tmp")
        shutil.copyfile(staging, tmp)
        os.replace(tmp, path)


def make_difficulty_layer(p0: pd.Series) -> pd.Series:
    """Map static difficulty p0 to the Plan §2 five layers (categorical string)."""
    labels = pd.Series(["easy"] * len(p0), index=p0.index, dtype=object)
    for lo, hi, label in LAYER_BOUNDARIES:
        if lo == hi:  # intractable special case
            labels[p0 == lo] = label
        else:
            labels[(p0 > lo) & (p0 <= hi)] = label
    return labels


def main() -> int:
    if not MIXK.exists():
        raise SystemExit(f"missing mixk parquet: {MIXK}")
    if not TEST.exists():
        raise SystemExit(f"missing test parquet: {TEST}")
    DST.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(MIXK)
    if P0_COL not in train.columns:
        raise SystemExit(f"missing {P0_COL!r} in {MIXK}")
    train = train.assign(difficulty_layer=make_difficulty_layer(train[P0_COL]))

    val = pd.read_parquet(TEST).head(VAL_ROWS).reset_index(drop=True)

    train_out = DST / "train.parquet"
    val_out = DST / "val_subset.parquet"
    write_parquet(train, train_out)
    write_parquet(val, val_out)

    layer_counts = train["difficulty_layer"].value_counts().sort_index().to_dict()
    missing_layer = int(train["difficulty_layer"].isna().sum())
    manifest = {
        "experiment": "EXP-004a",
        "seed": SEED,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_source": str(MIXK),
        "val_source": str(TEST),
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "val_rows_requested": VAL_ROWS,
        "difficulty_layer_counts": {str(k): int(v) for k, v in layer_counts.items()},
        "difficulty_layer_missing": missing_layer,
        "p0_column": P0_COL,
        "outputs": {"train": str(train_out), "val": str(val_out)},
    }
    manifest_out = DST / "_data_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    assert len(train) == 7473, len(train)
    assert missing_layer == 0
    assert len(val) == VAL_ROWS
    print("OK: prep outputs written under", DST)
    return 0


if __name__ == "__main__":
    sys.exit(main())