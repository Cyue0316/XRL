#!/usr/bin/env python3
"""Freeze the EXP-005b (Math / MATH) mixed-ratio-arm data manifest (Plan §5.2).

Goal
----
从 EXP-005 已冻结的 natural pool（6,045 题，剔 1,455 固定 probe）出发，构造 4 个
混合配比臂，验证"子集难度效应能否回到混合分布"（Gate M2 条件②的前置数据）：

    natural         原始分布（直接复制 EXP-005 natural/train.parquet）
    easy_heavy     Easy 60% / Frontier 30% / Hard 10%
    frontier_heavy Easy 20% / Frontier 60% / Hard 20%
    hard_heavy     Easy 10% / Frontier 30% / Hard 60%

为什么文件行数 = 116×64 = 7,424
------------------------------
verl `create_rl_sampler` 用 `RandomSampler(+data.seed)` 逐行 uniform 抽 64/step：
mixed 臂文件 7,424 行 = 恰好 1 个完整排列 = 全 run(116 步) 每步 64 行的曝光，
每行恰曝光 1 次 -> 训练曝光构成 = 文件构成 = 目标区域配比（期望精确）。
natural 臂 6,045 行 + 7,424 次 draw -> 第一轮排列全覆盖 + 第二轮前缀
(wrap 1.228x，与 EXP-005 manifest 的 avg_exposure=1.228 一致)。
因此所有臂总 draw 均为 7,424 -> 满足 §5.3「生成 prompt 数」对齐。

重复行安全（同 step 内同 prompt 多次曝光）
-----------------------------------------
`RLHFDataset.__getitem__` 按行走、去重；`sample_id` 是 prompt 级稳定 ID
(data_source+extra_info.index+prompt)，重复行 -> 相同 sample_id；
`trajectory_id` 含 global_step+group_index，区分同一步内的重复曝光。

Sampling / accounting
---------------------
* 区域预算：`largest_remainder(7,424, ratio)`；frontier 内部按行预算对半
  （frontier-easy 拿余数，确定性规则写进 manifest）。
* 每层按预算从该层池**有放回**抽样（层池不足则放回）；拼接后整表洗牌。
* unique / dup_rate / avg_exposure 都是**有放回抽样的经验值**，不能在 dry-run 中
  按 min(alloc, pool) 毛估 —— 脚本一律实测。
* frontier 内部对半的含义是"行预算对半"，等价于 f-hard 的 exposure 是池占比的
  若干倍（f-hard 池仅 544）；这是 §5.2 既定设计，勿与 size-matched 混读。

Outputs  (written under /mnt per project convention, never into the repo)
-------------------------------------------------------------------------
* `<dst>/<arm>/train.parquet`  每臂（natural 为逐字节复制）
* `<dst>/_data_manifest.json`  provenance + per-arm  budget/layer/unique 记账
* `<dst>/arm_index.json`       arm -> parquet 映射（同 EXP-005）

Usage
-----
    python3 scripts/prep_exp005b.py --dry-run    # 打印不写盘
    python3 scripts/prep_exp005b.py              # 正式冻结
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from prep_exp005 import LAYERS, write_parquet  # noqa: E402  (同 repo 脚本，staging-safe 落盘)

MNT_ROOT = Path("/mnt/amedelastic-et117-aidc/common/binzhou.cy")
DEFAULT_SRC = MNT_ROOT / "dataset/math/EXP-005/natural/train.parquet"
DEFAULT_PROBE_INDEX = MNT_ROOT / "dataset/math/EXP-005/probe_exclude_index.json"
DEFAULT_DST = MNT_ROOT / "dataset/math/EXP-005b"
RNG_SEED = 20250920              # 独立于 EXP-005 的 20250903（不同分布、无可比项）
BATCH_SIZE, BUDGET_STEPS = 64, 116
TARGET_ROWS = BATCH_SIZE * BUDGET_STEPS          # 7,424

REGION_ORDER = ["easy", "frontier", "hard"]
REGION_LAYERS = {
    "easy": ["easy"],
    "frontier": ["frontier-easy", "frontier-hard"],
    "hard": ["hard"],
}
ARMS = [
    ("natural", None),
    ("easy_heavy", {"easy": 0.6, "frontier": 0.3, "hard": 0.1}),
    ("frontier_heavy", {"easy": 0.2, "frontier": 0.6, "hard": 0.2}),
    ("hard_heavy", {"easy": 0.1, "frontier": 0.3, "hard": 0.6}),
]


def largest_remainder(total: int, ratios: dict[str, float]) -> dict[str, int]:
    """按 REGION_ORDER 分配 total，取整后余数逐项补到最大小数部分 region，总和==total。"""
    raw = {r: total * ratios[r] for r in REGION_ORDER}
    alloc = {r: int(v) for r, v in raw.items()}
    rem = total - sum(alloc.values())
    for r in sorted(REGION_ORDER, key=lambda r: -(raw[r] - alloc[r]))[:rem]:
        alloc[r] += 1
    return alloc


def layer_budgets(region_alloc: dict[str, int]) -> dict[str, int]:
    """region 预算 -> difficulty_layer 预算；frontier 内部对半（f-easy 拿余数）。"""
    out: dict[str, int] = {}
    for region, n in region_alloc.items():
        layers = REGION_LAYERS[region]
        if len(layers) == 1:
            out[layers[0]] = n
        else:
            q, r = divmod(n, 2)
            out["frontier-easy"], out["frontier-hard"] = q + r, q
    return out


def make_mixed_arm(pool: pd.DataFrame, layer_budget: dict[str, int],
                   rng: np.random.RandomState) -> pd.DataFrame:
    """每层按预算从该层池有放回抽行，拼接后整表洗牌。"""
    parts = []
    for layer, n in layer_budget.items():
        sub = pool[pool["difficulty_layer"] == layer]
        take = sub.index.to_numpy()
        chosen = take[rng.choice(len(take), size=n, replace=True)]
        parts.append(sub.loc[chosen])
    arm = pd.concat(parts)
    return arm.sample(frac=1.0, random_state=rng).reset_index(drop=True)


def exposure_stats(df: pd.DataFrame, layer_budget: dict[str, int]) -> dict:
    """有放回抽样后的经验记账（unique / dup / exposure，分层与全域）。"""
    key = (df["data_source"].astype(str) + ":" + df["extra_info"].map(lambda e: str(e["index"])))
    uniq = key.nunique()
    per_layer = {}
    for layer in LAYERS:
        sub = df[df["difficulty_layer"] == layer]
        if sub.empty:
            continue
        per_layer[layer] = len(sub) / sub["_key"].nunique()
    by_region = {}
    for region, layers in REGION_LAYERS.items():
        sub = df[df["difficulty_layer"].isin(layers)]
        if sub.empty:
            continue
        by_region[region] = len(sub) / sub["_key"].nunique()
    hist = key.value_counts().value_counts().sort_index().to_dict()
    return {
        "unique_prompts": int(uniq),
        "dup_rate": round(1.0 - uniq / len(df), 4),
        "avg_exposure_per_prompt": round(len(df) / uniq, 4),
        "avg_exposure_by_region": {k: round(v, 3) for k, v in by_region.items()},
        "avg_exposure_by_layer": {k: round(v, 3) for k, v in per_layer.items()},
        "exposure_hist": hist,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--probe-index", type=Path, default=DEFAULT_PROBE_INDEX)
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST)
    ap.add_argument("--seed", type=int, default=RNG_SEED)
    ap.add_argument("--dry-run", action="store_true", help="打印构造计划与记账，不写盘")
    args = ap.parse_args()

    if not args.src.exists():
        raise SystemExit(f"missing src parquet: {args.src}")
    if not args.probe_index.exists():
        raise SystemExit(f"missing probe index: {args.probe_index}")

    df = pd.read_parquet(args.src)
    df = df.reset_index(drop=True)
    df["_key"] = (df["data_source"].astype(str) + ":" + df["extra_info"].map(lambda e: str(e["index"])))
    probe_idx = set(json.loads(args.probe_index.read_text()))
    probe_leaks_src = int(df["extra_info"].map(lambda e: int(e["index"])).isin(probe_idx).sum())
    if probe_leaks_src != 0:
        raise SystemExit(f"src parquet 含 {probe_leaks_src} 个 probe index——拒绝冻结")
    pool_layer_counts = df["difficulty_layer"].value_counts().reindex(LAYERS).fillna(0).astype(int)

    rng = np.random.RandomState(args.seed)
    arms: dict[str, pd.DataFrame] = {}
    arms_info: dict[str, dict] = {}
    budget_note = (
        f"train-time RandomSampler(data.seed) over the arm parquet = one full permutation per epoch; "
        f"mixed arms {TARGET_ROWS} rows = exactly 1 epoch (116 steps x 64); "
        f"natural arm wraps to {TARGET_ROWS} draws = 1.228x (same as EXP-005)."
    )

    # natural = 拷贝源
    arms["natural"] = df.drop(columns=["_key"])
    arms_info["natural"] = {
        "strategy": "copy of EXP-005 natural/train.parquet",
        "total_rows": int(len(df)),
        "train_draws_total": BATCH_SIZE * BUDGET_STEPS,
        "region_ratio": {"easy": 0.620, "frontier": 0.270, "hard": 0.109},
        "region_row_counts": {"easy": 3751, "frontier": 1634, "hard": 660},
        "layer_row_counts": pool_layer_counts.to_dict(),
        "with_replacement": False,
        "unique_prompts": int(len(df)),
        "dup_rate": 0.0,
        "avg_exposure_per_prompt": round(TARGET_ROWS / len(df), 3),
        "avg_exposure_by_region": {k: round(TARGET_ROWS / len(df), 3) for k in REGION_ORDER},
        "probe_excluded": True,
        "probe_leaks": 0,
    }

    for slug, ratio in ARMS[1:]:
        region_alloc = largest_remainder(TARGET_ROWS, ratio)
        lb = layer_budgets(region_alloc)
        arm = make_mixed_arm(df, lb, rng)
        leak = int(arm["extra_info"].map(lambda e: int(e["index"])).isin(probe_idx).sum())
        ex = exposure_stats(arm, lb)
        arms[slug] = arm.drop(columns=["_key"])
        region_counts = {
            r: int(arm["difficulty_layer"].isin(REGION_LAYERS[r]).sum()) for r in REGION_ORDER
        }
        arms_info[slug] = {
            "strategy": "region-mixed with replacement, TARGET_ROWS=7424",
            "region_ratio": ratio,
            "total_rows": TARGET_ROWS,
            "train_draws_total": TARGET_ROWS,
            "region_row_counts": region_counts,
            "layer_row_counts": lb,
            "with_replacement": True,
            **ex,
            "probe_excluded": True,
            "probe_leaks": int(leak),
        }

    manifest_arms = {}
    for slug, frame in arms.items():
        manifest_arms[slug] = {"train_file": None, **arms_info[slug]}
        manifest_arms[slug]["layer_row_counts"] = (
            frame["difficulty_layer"].value_counts().reindex(LAYERS).fillna(0).astype(int).to_dict()
            if slug != "natural" else arms_info[slug]["layer_row_counts"])

    if args.dry_run:
        print(json.dumps({
            "src": str(args.src), "src_rows": int(len(df)),
            "pool_layer_counts": pool_layer_counts.to_dict(),
            "probe_leaks_src": probe_leaks_src,
            "budget": {"batch_size": BATCH_SIZE, "optimizer_updates": BUDGET_STEPS,
                       "train_draws_total": TARGET_ROWS},
            "sampler_note": budget_note,
            "arms": manifest_arms,
        }, indent=2, ensure_ascii=False))
        return 0

    args.dst.mkdir(parents=True, exist_ok=True)
    for slug, frame in arms.items():
        out = args.dst / slug / "train.parquet"
        write_parquet(frame, out)
        manifest_arms[slug]["train_file"] = str(out)

    manifest = {
        "experiment": "EXP-005b",
        "stage": "data-manifest-freeze",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/prep_exp005b.py",
        "src": str(args.src),
        "src_rows": int(len(df)),
        "src_manifest": str(MNT_ROOT / "dataset/math/EXP-005/_data_manifest.json"),
        "probe_index": str(args.probe_index),
        "probe_prompts": len(probe_idx),
        "probe_excluded_from_all_arms": True,
        "selection_seed": args.seed,
        "budget": {"train_batch_size": BATCH_SIZE, "optimizer_updates": BUDGET_STEPS,
                   "train_draws_total": TARGET_ROWS, "rollout.n": 8},
        "sampler_note": budget_note,
        "arms": manifest_arms,
        "outputs": {"root": str(args.dst)},
    }
    write_json_safe(args.dst / "_data_manifest.json", manifest)
    write_json_safe(args.dst / "arm_index.json", {
        "arm_index": {s: m["train_file"] for s, m in manifest_arms.items()},
        "train_files": {s: m["train_file"] for s, m in manifest_arms.items()},
    })
    print(json.dumps({s: {k: m[k] for k in
                          ("strategy", "region_ratio", "region_row_counts", "layer_row_counts",
                           "total_rows", "unique_prompts", "dup_rate", "avg_exposure_per_prompt",
                           "probe_leaks")} for s, m in manifest_arms.items()}, indent=2, ensure_ascii=False))
    print("OK: EXP-005b data-manifest freeze written under", args.dst)
    return 0


def write_json_safe(path: Path, obj: dict) -> None:
    import os
    import shutil
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        staging = Path(td) / path.name
        staging.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp = Path(str(path) + ".fuse_tmp")
        shutil.copyfile(staging, tmp)
        os.replace(tmp, path)


if __name__ == "__main__":
    sys.exit(main())