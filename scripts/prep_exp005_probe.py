#!/usr/bin/env python3
"""Build the fixed probe set for EXP-005 (Plan §3) from the EXP-004a train parquet.

The probe is carved out of the training data and must not participate in any
experiment arm's updates; ``probe_exclude_index.json`` is consumed by the
EXP-005 subset prep to exclude these prompts.

Outputs (written next to the source data on /mnt, never into the repo)
----------------------------------------------------------------------
``<dst>/probe.parquet``           selected rows, identical schema to the source
                                  (loadable via the same create_rl_dataset path).
``<dst>/_probe_manifest.json``    provenance, per-section counts, selection seed,
                                  and the sample_id list of every probe prompt.
``<dst>/probe_exclude_index.json`` sorted union of ``extra_info.index`` values.

Selection
---------
* five difficulty layers × up to ``--per-layer`` prompts each (all if fewer),
  stratified uniform within layer, RNG fixed by ``--seed``;
* one ``natural`` section of ``--natural`` prompts drawn uniformly from the
  remaining pool (i.e. following the original data distribution), disjoint
  from the layered picks so every probe prompt has exactly one section.

sample_id convention: ``make_sample_id(data_source, extra_info.index,
prompt=list-of-messages)`` — identical to the trainer-side minting
(verl/utils/dataset/rl_dataset.py), so probe dumps join 1:1 by sample_id.

Note: difficulty labels are the EXP-001b flexible-scorer product. When the
normalised-flexible re-bucketing lands, re-run this script with ``--src``
pointing at the rescored parquet (or just re-derive layer attributions for the
same sample_ids; the probe *set* is meant to stay fixed once frozen).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xrl_analysis.identity import make_sample_id  # noqa: E402

from prep_exp004a import write_parquet  # noqa: E402  (staging-safe OSSFS write)

MNT_ROOT = Path("/mnt/amedelastic-et117-aidc/common/binzhou.cy")
DEFAULT_SRC = MNT_ROOT / "dataset/gsm8k/EXP-004a/train.parquet"
# probe is an EXP-005 artifact derived from the EXP-004a train parquet
DEFAULT_DST = MNT_ROOT / "dataset/gsm8k/EXP-005"
LAYERS = ["intractable", "hard", "frontier-hard", "frontier-easy", "easy"]


def row_sample_id(row) -> str:
    prompt = [dict(m) for m in row["prompt"]]
    return make_sample_id(str(row["data_source"]), int(row["extra_info"]["index"]), prompt=prompt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--dst", type=Path, default=None, help="defaults to --src parent dir")
    ap.add_argument("--per-layer", type=int, default=256)
    ap.add_argument("--natural", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20250901)
    args = ap.parse_args()

    src: Path = args.src
    dst: Path = args.dst or DEFAULT_DST
    if not src.exists():
        raise SystemExit(f"missing source parquet: {src}")

    df = pd.read_parquet(src)
    for col in ("difficulty_layer", "extra_info", "prompt", "data_source"):
        if col not in df.columns:
            raise SystemExit(f"missing column {col!r} in {src}")
    df = df.reset_index(drop=True)
    df["_index"] = df["extra_info"].map(lambda e: int(e["index"]))

    rng = np.random.RandomState(args.seed)
    picked_pos: list[int] = []
    sections: dict[str, list[int]] = {}

    for layer in LAYERS:
        pos = np.flatnonzero(df["difficulty_layer"].to_numpy() == layer)
        take = min(args.per_layer, len(pos))
        choice = np.sort(rng.choice(pos, size=take, replace=False)) if take else np.array([], dtype=int)
        sections[layer] = choice.tolist()
        picked_pos.extend(choice.tolist())

    remaining = np.setdiff1d(np.arange(len(df)), np.asarray(picked_pos, dtype=int))
    take_nat = min(args.natural, len(remaining))
    natural = np.sort(rng.choice(remaining, size=take_nat, replace=False)) if take_nat else np.array([], dtype=int)
    sections["natural"] = natural.tolist()

    all_pos = sorted(p for sec in sections.values() for p in sec)
    probe = df.iloc[all_pos].sort_values("_index").drop(columns=["_index"]).reset_index(drop=True)

    probe_out = dst / "probe.parquet"
    write_parquet(probe, probe_out)

    # sample_ids minted exactly like the trainer does
    section_of_pos = {p: name for name, sec in sections.items() for p in sec}
    df_by_pos = df.iloc[all_pos]
    sample_ids: dict[str, str] = {}
    for pos, (_, row) in zip(all_pos, df_by_pos.iterrows()):
        sample_ids.setdefault(section_of_pos[pos], []).append(row_sample_id(row))

    exclude_index = sorted(int(df.iloc[p]["_index"]) for p in all_pos)
    exclude_out = dst / "probe_exclude_index.json"
    exclude_out.write_text(json.dumps(exclude_index) + "\n")

    manifest = {
        "experiment": "EXP-005",
        "artifact": "fixed-probe",
        "created_by": "scripts/prep_exp005_probe.py",
        "source": str(src),
        "source_rows": int(len(df)),
        "selection_seed": args.seed,
        "per_layer_cap": args.per_layer,
        "natural_cap": args.natural,
        "sections": {name: len(sec) for name, sec in sections.items()},
        "total_probe_prompts": int(len(probe)),
        "exclude_count": len(exclude_index),
        "sample_ids_by_section": sample_ids,
        "label_note": "difficulty_layer from EXP-001b flexible scorer; see EXP-004a correction on format-trap label noise",
        "outputs": {"probe": str(probe_out), "exclude_index": str(exclude_out)},
    }
    manifest_out = dst / "_probe_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    print(json.dumps({k: v for k, v in manifest.items() if k != "sample_ids_by_section"}, indent=2, ensure_ascii=False))
    assert len(probe) == len(exclude_index) == sum(manifest["sections"].values())
    assert len(set(exclude_index)) == len(exclude_index), "duplicate probe indices"
    print("OK: probe written under", dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
