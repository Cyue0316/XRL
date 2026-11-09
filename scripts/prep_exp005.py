#!/usr/bin/env python3
"""Freeze the EXP-005 (Math / GSM8K) training-data manifest (Plan §5).

Inputs
------
* ``--src``  rescaled gsm8k ``mix_difficulty.parquet`` (EXP-001b buckets
  re-labelled with the normalised-flexible scorer; ``difficulty_raw_success_rate``
  is the p0 that drives the Plan §2 five-layer mapping).
* ``--probe-index``  ``probe_exclude_index.json`` (the frozen 1,343-prompt
  probe; those prompts never enter any arm's training data).
* ``--probe``  the frozen ``probe.parquet`` — its ``difficulty_layer`` column is
  re-derived from ``--src`` for the SAME sample_ids (the probe *set* stays fixed).

Outputs  (written under /mnt per project convention, never into the repo)
--------------------------------------------------------------------------
Per arm ``<dst>/<arm>/train.parquet`` (original schema + ``difficulty_layer``):

* ``natural``       full pool minus probe  — EXP-005 natural baseline
* ``easy_only``     easy layer only
* ``frontier_only`` frontier-easy + frontier-hard
* ``hard_only``     hard layer only
* ``natural_size_matched_<subset>``  the same unique-prompt count drawn
  uniformly from the full pool (the §5.1 ``subset - size-matched`` control)
* ``curriculum_1``  identical to ``natural``; the adaptive stage weights are a
  train-time schedule measured on the probe (Plan §5.4), so the frozen data is
  just the full pool.

``<dst>/_data_manifest.json``  provenance + per-arm budget accounting
(unique prompts, steps/epoch, effective epochs, average exposure per prompt,
layer mix, probe exclusion). ``<dst>/arm_index.json`` maps arm -> parquet.

Budget alignment (Plan §5.3): every arm trains for the SAME number of optimizer
updates (``--budget-steps``, default 116 = EXP-004 natural's update count) at the
same ``--batch-size`` (64) and identical rollout config; smaller arms simply
repeat-cover their small pools (more effective epochs, higher exposure per
prompt), which the manifest records verbatim. intractable / trivial-only
diagnostic arms are vacuous here because the frozen probe already contains all
63 intractable prompts (and trivial ⊂ easy), so no training pool remains.

Usage
-----
preview with current (pre-rescore) labels:
  python scripts/prep_exp005.py --dry-run
final freeze after the normalised-flexible re-bucketing lands:
  python scripts/prep_exp005.py --src <rescaled.parquet> [--write-probe-labels]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

MNT_ROOT = Path("/mnt/amedelastic-et117-aidc/common/binzhou.cy")
DEFAULT_SRC = MNT_ROOT / "dataset/gsm8k/Qwen2.5-Math-1.5B_mixk/mix_difficulty.parquet"
DEFAULT_PROBE = MNT_ROOT / "dataset/gsm8k/EXP-005/probe.parquet"
DEFAULT_PROBE_INDEX = MNT_ROOT / "dataset/gsm8k/EXP-005/probe_exclude_index.json"
DEFAULT_DST = MNT_ROOT / "dataset/gsm8k/EXP-005"
P0_COL = "difficulty_raw_success_rate"
# reference run: EXP-004 strict natural baseline -> 7,473 prompts / 64 = 116 update(s)
DEFAULT_BUDGET_STEPS = 116
DEFAULT_BATCH_SIZE = 64
RNG_SEED = 20250903

LAYER_BOUNDARIES = [
    # (include_lower, upper, label) -> intractable is exactly 0, easy is >= 0.8
    (0.0, 0.0, "intractable"),
    (0.0, 0.2, "hard"),
    (0.2, 0.5, "frontier-hard"),
    (0.5, 0.8, "frontier-easy"),
    (0.8, 1.01, "easy"),
]
LAYERS = ["intractable", "hard", "frontier-hard", "frontier-easy", "easy"]
SUBSET_ARMS = [
    # (arm_slug, layers, purpose)
    ("easy_only", ["easy"], "easy-only: already-mastered material"),
    ("frontier_only", ["frontier-hard", "frontier-easy"], "frontier-only: learnable frontier"),
    ("hard_only", ["hard"], "hard-only: exploration / gradient-conflict regime"),
]


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write parquet, staging locally first (pyarrow errno5 on this mount).

    Alluxio-FUSE only commits bytes on rename (2026-09-03 infra finding): copy
    to a sibling tmp then ``os.replace``, not straight to the final path.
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


def arm_budget(pool: int, budget_steps: int, batch_size: int) -> dict:
    """Budget accounting for one arm (Plan §5.3), all arms share budget_steps."""
    steps_per_epoch = max(1, pool // batch_size)
    effective_epochs = budget_steps * batch_size / pool if pool else 0.0
    avg_exposure = budget_steps * batch_size / pool if pool else 0.0  # draws / prompt
    return {
        "unique_prompts": int(pool),
        "batch_size": batch_size,
        "optimizer_updates": int(budget_steps),
        "steps_per_epoch": int(steps_per_epoch),
        "effective_epochs": round(effective_epochs, 3),
        "avg_exposure_per_prompt": round(avg_exposure, 3),
        "with_replacement": pool < budget_steps * batch_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    ap.add_argument("--probe-index", type=Path, default=DEFAULT_PROBE_INDEX)
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST)
    ap.add_argument("--budget-steps", type=int, default=DEFAULT_BUDGET_STEPS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=RNG_SEED)
    ap.add_argument("--write-probe-labels", action="store_true",
                    help="also re-derive difficulty_layer in the frozen probe.parquet")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without writing anything")
    args = ap.parse_args()

    if not args.src.exists():
        raise SystemExit(f"missing src parquet: {args.src}")
    if not args.probe_index.exists():
        raise SystemExit(f"missing probe index: {args.probe_index}")
    if P0_COL not in pd.read_parquet(args.src, columns=[P0_COL]).columns:
        raise SystemExit(f"missing {P0_COL!r} in {args.src}")

    df = pd.read_parquet(args.src)
    if "difficulty_layer" not in df.columns:
        df = df.assign(difficulty_layer=make_difficulty_layer(df[P0_COL]))
    df["_idx"] = df["extra_info"].map(lambda e: int(e["index"]))
    probe_idx = set(json.loads(args.probe_index.read_text()))
    df["_in_probe"] = df["_idx"].isin(probe_idx)
    pool = df[~df["_in_probe"]].reset_index(drop=True)
    full_layer_counts = df["difficulty_layer"].value_counts().reindex(LAYERS).fillna(0).astype(int)
    pool_layer_counts = pool["difficulty_layer"].value_counts().reindex(LAYERS).fillna(0).astype(int)

    rng = np.random.RandomState(args.seed)
    arms: dict[str, dict] = {}
    manifest_arms: dict[str, dict] = {}

    # natural arm: full pool minus probe
    natural = pool.copy()
    arms["natural"] = natural

    # subset arms + their size-matched controls
    for slug, layers, purpose in SUBSET_ARMS:
        subset = pool[pool["difficulty_layer"].isin(layers)].reset_index(drop=True)
        arms[slug] = subset
        control_slug = f"natural_size_matched_{slug.replace('_only', '')}"
        control = pool.sample(n=len(subset), replace=False, random_state=rng).reset_index(drop=True)
        arms[control_slug] = control

    # curriculum_1 pool == natural (adaptive weights are train-time)
    arms["curriculum_1"] = natural.copy()

    if args.dry_run:
        probe_uncovered = sorted(probe_idx - set(df[df["_in_probe"]]["_idx"]))
        print(json.dumps({
            "src": str(args.src),
            "total_rows": int(len(df)),
            "probe_excluded": int(df["_in_probe"].sum()),
            "pool_rows": int(len(pool)),
            "full_layer_counts": full_layer_counts.to_dict(),
            "pool_layer_counts": pool_layer_counts.to_dict(),
            "probe_indices_missing_from_src": probe_uncovered,
        }, indent=2, ensure_ascii=False))
        print("--- arms (dry run, nothing written) ---")
        for slug, frame in arms.items():
            lc = frame["difficulty_layer"].value_counts().to_dict()
            print(f"{slug:38s} rows={len(frame):5d} layers={lc}")
        return 0

    args.dst.mkdir(parents=True, exist_ok=True)
    artifact = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                "arm_index": {}, "train_files": {}}
    for slug, frame in arms.items():
        arm_dir = args.dst / slug
        out = arm_dir / "train.parquet"
        write_parquet(frame.drop(columns=["_idx", "_in_probe"]), out)
        layer_counts = frame["difficulty_layer"].value_counts().reindex(LAYERS).fillna(0).astype(int)
        budget = arm_budget(len(frame), args.budget_steps, args.batch_size)
        manifest_arms[slug] = {
            "train_file": str(out),
            "purpose": {"natural": "EXP-005 natural baseline (full pool minus probe)",
                        "curriculum_1": "full pool; adaptive stage weights applied at train time (Plan §5.4)"}.get(slug, ""),
            **budget,
            "difficulty_layer_counts": layer_counts.to_dict(),
            "probe_excluded": True,
        }
        artifact["arm_index"][slug] = str(out)
        artifact["train_files"][slug] = str(out)

    # overlap of each size-matched control with its subset arm (sampled with seed)
    for slug, layers, purpose in SUBSET_ARMS:
        subset = arms[slug]
        control = arms[f"natural_size_matched_{slug.replace('_only', '')}"]
        inter = len(set(subset["_idx"]) & set(control["_idx"]))
        manifest_arms[f"natural_size_matched_{slug.replace('_only', '')}"].update(
            {"subset_matched": slug, "overlap_with_subset": int(inter)})

    manifest = {
        "experiment": "EXP-005",
        "stage": "data-manifest-freeze",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "src": str(args.src),
        "src_rows": int(len(df)),
        "scorer_note": "difficulty labels come from src p0 (normalised-flexible after re-bucketing; pre-rescore fallback documented in src manifest)",
        "probe_index": str(args.probe_index),
        "probe_prompts": int(df["_in_probe"].sum()),
        "probe_excluded_from_all_arms": True,
        "selection_seed": args.seed,
        "reference": {"EXP-004_natural_optimizer_updates": args.budget_steps,
                      "batch_size": args.batch_size,
                      "rollout.n": 8},
        "full_layer_counts": full_layer_counts.to_dict(),
        "pool_layer_counts": pool_layer_counts.to_dict(),
        "arms": manifest_arms,
        "vacuous_arms": {
            "intractable_only": "all 63 intractable prompts are inside the frozen probe; no training pool remains",
            "trivial_only": "p0==1 trivial prompts live inside the easy layer; not isolated separately",
        },
        "outputs": {"root": str(args.dst)},
    }
    (args.dst / "_data_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (args.dst / "arm_index.json").write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n")

    if args.write_probe_labels:
        probe = pd.read_parquet(args.probe)
        labels_by_idx = dict(zip(df["_idx"], df["difficulty_layer"]))
        probe["_idx"] = probe["extra_info"].map(lambda e: int(e["index"]))
        missing = [i for i in probe["_idx"] if int(i) not in labels_by_idx]
        probe = probe.assign(difficulty_layer=probe["_idx"].map(lambda i: labels_by_idx.get(int(i))))
        probe = probe.drop(columns=["_idx"]).reset_index(drop=True)
        write_parquet(probe, args.probe)
        if missing:
            print(f"WARNING: {len(missing)} probe indices not in src labels:", missing[:10])
        print(f"probe difficulty_layer re-derived (same {len(probe)}-prompt set) -> {args.probe}")

    print(json.dumps(manifest_arms, indent=2, ensure_ascii=False))
    print("OK: EXP-005 data-manifest freeze written under", args.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())