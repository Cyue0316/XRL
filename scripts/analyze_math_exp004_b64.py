#!/usr/bin/env python3
"""EXP-004-math b64 (117-step, train_batch_size=64) analysis.

与 58 步旧 run(batch=128)的差异:本 run 训练配置里 `test_freq=1` / `gradient.every=1`,
训练 loop 每步都在 1,557 题固定评测集上 dump 逐样本 validation(TP8 greedy,
math_verify 打分)—— dense 评测由训练 loop 原生完成,无需 58-ckpt 离线 TP1 补测。
逐样本翻转噪声底沿用旧 run 的跨解码栈(TP8↔TP1)校准值 ~0.06(见实验组文档 §口径校准)。

Inputs (seed42 analysis_artifacts)
----------------------------------
    rollouts/validation/<step>.jsonl   训练内逐步 validation(step 0..117,每步 1,557 题)
    rollouts/train/<step>.jsonl        逐 trajectory 训练指标(step 1..117,含 difficulty_layer)
    gradients/step=<k>/bucket_metrics.jsonl   分桶梯度(step 1..117)

Outputs (under <artifacts>/reports/b64/)
----------------------------------------
    validation_summary.csv     per-step per-source pass@1(step 0..117)
    correct_matrix.parquet   逐样本 × 逐步 0/1 矩阵 + meta(供报告脚本复用;
                             实为 CSV——Alluxio FUSE 上 pyarrow 流式写报 EIO)
    sample_onset.csv           逐样本 onset 分类
    train_layer_metrics.csv    (step, layer) 的 acc / nzadv / length / n
    gradient_buckets.csv       (step, bucket) 的 grad_norm / sample_count
    fig_curves.png / fig_onset_hist.png / fig_churn.png /
    fig_train_layers.png / fig_grad_buckets.png
    stdout 摘要(供实验组文档回填)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_math_exp004_dense import (  # noqa: E402
    SOURCES, SRC_SHORT, LAYERS, LAYER_COLORS, build_correctness_matrix, stable_onsets,
)

DEFAULT_ROOT = ("/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/"
                "EXP-004-math/seeds/seed42/analysis_artifacts")
EXPECTED_STEPS = 117


def per_step_summary(correct: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    steps = [c for c in correct.columns if c != "sample_id"]
    m = correct.merge(meta, on="sample_id")
    out = {"step": steps, "overall": [correct[s].mean() for s in steps]}
    for src, short in SOURCES:
        sub = m[m["data_source"] == src]
        out[short] = [sub[s].mean() for s in steps]
    return pd.DataFrame(out)


def gradient_dynamics(grad_root: Path) -> pd.DataFrame:
    recs = []
    for d in sorted(grad_root.glob("step=*"), key=lambda x: int(x.name.split("=")[1])):
        step = int(d.name.split("=")[1])
        for line in open(d / "bucket_metrics.jsonl"):
            if not line.strip():
                continue
            r = json.loads(line)
            m = r.get("actor_metrics") or {}
            recs.append({
                "step": step,
                "bucket": r["bucket"],
                "grad_norm_task": m.get("actor/grad_norm/task"),
                "grad_norm_total": m.get("actor/grad_norm/total"),
                "sample_count": r.get("sample_count"),
                "usable_sample_count": r.get("usable_sample_count"),
                "skipped": bool(r.get("skipped", False)),
            })
    return pd.DataFrame(recs)


def layer_onsets(tdf: pd.DataFrame, threshold: float = 0.5, window: int = 5,
                 persist: int = 5) -> pd.DataFrame:
    """每层学习前沿 onset:滑动准确率首次持续 >= threshold 的 step。

    口径与 gsm8k exp004 报告(``exp004_dynamics_report.learning_frontier_onset``)一致:
    window=5 中心滑动平均,persist=5 防小桶偶发翻转。
    """
    recs = []
    for layer in ["easy", "frontier-easy", "frontier-hard", "hard", "intractable"]:
        sub = tdf[tdf["difficulty_layer"] == layer].sort_values("step")
        if sub.empty:
            recs.append({"layer": layer, "onset_step": None})
            continue
        acc = sub["acc"].reset_index(drop=True).rolling(window, min_periods=1, center=True).mean().to_numpy()
        steps = sub["step"].to_numpy()
        onset = None
        if len(acc) >= persist:
            ok = acc >= threshold
            for i in range(len(acc) - persist + 1):
                if ok[i:i + persist].all():
                    onset = int(steps[i])
                    break
        recs.append({
            "layer": layer,
            "onset_step": onset,
            "initial_acc": float(sub["acc"].iloc[0]),
            "final_acc": float(sub["acc"].iloc[-1]),
            "max_step_acc": float(sub["acc"].max()),
            "present_steps": int(len(sub)),
            "threshold": threshold,
        })
    return pd.DataFrame(recs)


def train_layer_metrics(train_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(train_dir.glob("*.jsonl"), key=lambda x: int(x.stem)):
        step = int(p.stem)
        recs = {}
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                layer = r.get("difficulty_layer")
                if layer is None:
                    continue
                a = recs.setdefault(layer, [0.0, 0.0, 0.0, 0])
                a[0] += float(r["score"])
                adv = r.get("response_advantage_mean") or 0.0
                a[1] += 1.0 if abs(adv) > 1e-9 else 0.0
                a[2] += float(r.get("response_token_count") or 0.0)
                a[3] += 1
        for layer, (s, nz, ln, n) in recs.items():
            rows.append({"step": step, "difficulty_layer": layer,
                         "acc": s / n, "nzadv": nz / n, "length": ln / n, "n": n})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts-root", default=DEFAULT_ROOT)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    root = Path(args.artifacts_root)
    out_dir = Path(args.out_dir) if args.out_dir else root / "reports" / "b64"
    out_dir.mkdir(parents=True, exist_ok=True)

    val_dir = root / "rollouts" / "validation"
    val_files = sorted(val_dir.glob("*.jsonl"), key=lambda x: int(x.stem))
    steps_found = [int(p.stem) for p in val_files]
    print(f"validation steps found: {len(val_files)} "
          f"(min={min(steps_found)}, max={max(steps_found)}, expected 0..{EXPECTED_STEPS})")

    # ---- correctness matrix + per-step summary ----
    correct, meta = build_correctness_matrix(val_dir, val_dir / "0.jsonl")
    step_cols = sorted(c for c in correct.columns if c != "sample_id")
    # 一次性组装避免逐列 insert 的碎片化(118 列)
    correct = pd.concat([correct[["sample_id"]], correct[step_cols]], axis=1)
    n_per_step = correct.drop(columns=["sample_id"]).notna().sum()
    assert (n_per_step == len(meta)).all(), \
        f"per-step sample count mismatch: {n_per_step[n_per_step != len(meta)]}"
    print(f"samples: {len(meta)}; every step has full coverage")

    # Alluxio FUSE 上 pyarrow ParquetWriter 报 Errno 5(见 runbook/memory),用 CSV。
    cm = correct.merge(meta, on="sample_id")
    cm.to_csv(out_dir / "correct_matrix.csv", index=False)

    summ = per_step_summary(correct, meta)
    summ.to_csv(out_dir / "validation_summary.csv", index=False)

    # ---- per-sample onset ----
    on = stable_onsets(correct)
    on["data_source"] = meta["data_source"].map(SRC_SHORT)
    on.to_csv(out_dir / "sample_onset.csv", index=False)

    learned = on[(~on["correct_step0"]) & on["onset_step"].notna()]
    lost = on[on["correct_step0"] & ~on["correct_final"]]
    never = on[on["onset_step"].isna() & ~on["correct_step0"]]
    always = on[on["correct_step0"] & (on["onset_step"] == 0) & on["correct_final"]]
    flaky = on[on["correct_step0"] & (on["onset_step"] != 0) & on["correct_final"]]
    unstable = on[(on["onset_step"].notna()) & (on["mean_correct"] < 0.9) & (~on["correct_step0"])]

    # ---- train layer + gradient dynamics ----
    tdf = train_layer_metrics(root / "rollouts" / "train")
    tdf.to_csv(out_dir / "train_layer_metrics.csv", index=False)
    onset_df = layer_onsets(tdf)
    onset_df.to_csv(out_dir / "layer_onset.csv", index=False)
    gdf = gradient_dynamics(root / "gradients")
    gdf.to_csv(out_dir / "gradient_buckets.csv", index=False)

    # ---- fig 1: curves ----
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
    panels = [("overall", f"Overall (n={len(meta)})")] + [
        (s, f"{s} (n={n})") for s, n in
        [("MATH-500", 500), ("AIME24", 30), ("AMC", 83), ("MinervaMath", 272), ("OlympiadBench", 672)]]
    for ax, (col, title) in zip(axes.flat, panels):
        ax.plot(summ["step"], summ[col], lw=1.4, color="#1f77b4")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("EXP-004-math seed42 b64: greedy pass@1 per step (step 0 = base)", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_curves.png", dpi=130)
    plt.close(fig)

    # ---- fig 2: onset histogram ----
    max_step = int(max(c for c in correct.columns if c != "sample_id"))
    fig, ax = plt.subplots(figsize=(10, 4))
    src_order = [s for _, s in SOURCES]
    bottoms = np.zeros(max_step)
    bins = np.arange(1, max_step + 2) - 0.5
    for src in src_order:
        vals = learned[learned["data_source"] == src]["onset_step"].to_numpy()
        h, _ = np.histogram(vals, bins=bins)
        ax.bar(np.arange(1, max_step + 1), h, bottom=bottoms, label=src, width=0.9)
        bottoms += h
    ax.set_xlabel("first stably-correct step (onset)")
    ax.set_ylabel("# samples")
    ax.set_title(f"Per-sample onset of stable correctness (n learned = {len(learned)})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_onset_hist.png", dpi=130)
    plt.close(fig)

    # ---- fig 3: churn ----
    steps = [c for c in correct.columns if c != "sample_id"]
    X = correct[steps].to_numpy()
    churn = np.abs(np.diff(X, axis=1)).mean(axis=0)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(steps[1:], churn, lw=1.2, color="#7b2cbf")
    ax.axhline(0.06, ls="--", lw=1, color="#898781")
    ax.set_xlabel("step")
    ax.set_ylabel("flip rate vs previous step")
    ax.set_title("Per-step sample churn (greedy); dashed = 旧 run TP8↔TP1 跨解码噪声底 0.06")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_churn.png", dpi=130)
    plt.close(fig)

    # ---- fig 4: train-side difficulty layer dynamics ----
    if not tdf.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        for layer in LAYERS:
            sub = tdf[tdf["difficulty_layer"] == layer].sort_values("step")
            if sub.empty:
                continue
            sm = sub["acc"].rolling(5, min_periods=1, center=True).mean()
            axes[0].plot(sub["step"], sm, color=LAYER_COLORS[layer], lw=1.2, label=layer)
            sm2 = sub["nzadv"].rolling(5, min_periods=1, center=True).mean()
            axes[1].plot(sub["step"], sm2, color=LAYER_COLORS[layer], lw=1.2, label=layer)
        axes[0].set_title("train rollout acc by difficulty_layer (5-step smooth)")
        axes[1].set_title("nonzero-advantage fraction by layer")
        for ax in axes:
            ax.set_xlabel("step"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_train_layers.png", dpi=130)
        plt.close(fig)

    # ---- fig 5: gradient bucket dynamics ----
    if not gdf.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        buckets = [b for b in LAYERS if b in set(gdf["bucket"])]
        for b in buckets:
            sub = gdf[gdf["bucket"] == b].sort_values("step")
            sub = sub[sub["grad_norm_task"].notna()]
            sm = sub["grad_norm_task"].rolling(5, min_periods=1, center=True).mean()
            axes[0].plot(sub["step"], sm, color=LAYER_COLORS[b], lw=1.2, label=b)
        sub_all = gdf[gdf["bucket"] == "all"].sort_values("step")
        axes[0].plot(sub_all["step"], sub_all["grad_norm_task"].rolling(5, min_periods=1, center=True).mean(),
                     color="#333333", lw=1.4, ls="--", label="all")
        axes[0].set_title("per-bucket task grad_norm (5-step smooth)")
        axes[0].set_yscale("log")
        # share of bucket task grad norm (5 layers only, intractable missing→0)
        piv = gdf[gdf["bucket"].isin(buckets)].pivot_table(
            index="step", columns="bucket", values="grad_norm_task")
        share = piv.div(piv.sum(axis=1), axis=0)
        for b in buckets:
            if b not in share.columns:
                continue
            sm = share[b].rolling(5, min_periods=1, center=True).mean()
            axes[1].plot(share.index, sm, color=LAYER_COLORS[b], lw=1.2, label=b)
        axes[1].set_title("share of bucket task grad_norm (5-step smooth)")
        for ax in axes:
            ax.set_xlabel("step"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_grad_buckets.png", dpi=130)
        plt.close(fig)

    # ---- printed summary for the doc ----
    s = summ.set_index("step")
    print("\n== per-step overall pass@1 (selected) ==")
    for st in [0, 1, 2, 5, 10, 20, 30, 40, 50, 60, 80, 100, 114, 117]:
        if st in s.index:
            r = s.loc[st]
            print(f"step {st:>3}: overall {r['overall']:.4f} | MATH-500 {r['MATH-500']:.3f} "
                  f"AIME {r['AIME24']:.3f} AMC {r['AMC']:.3f} Minerva {r['MinervaMath']:.3f} Olymp {r['OlympiadBench']:.3f}")
    print("\n== peaks ==")
    for col in ["overall"] + [s2 for _, s2 in SOURCES]:
        idx = summ[col].idxmax()
        print(f"{col:<15} peak {summ.loc[idx, col]:.4f} @ step {int(summ.loc[idx, 'step'])} "
              f"(base {s[col].iloc[0]:.4f}, final {s[col].iloc[-1]:.4f})")
    print("\n== sample categories ==")
    print(f"always correct (onset 0, correct@final): {len(always)}")
    print(f"learned (stable onset > 0):              {len(learned)}  (median onset {learned['onset_step'].median()})")
    print(f"  of which unstable (<0.9 mean correct): {len(unstable)}")
    print(f"lost (correct@0, wrong@final):           {len(lost)}")
    print(f"flaky (base-correct, unstable, correct@final): {len(flaky)}")
    print(f"never stably correct:                    {len(never)}")
    print("\n== onset by test set ==")
    print(learned.groupby("data_source")["onset_step"].agg(["count", "median", "mean"]).round(2))
    print("\n== 训练侧难度层学习前沿 onset(acc ≥ 0.5,5 步滑动,持续 5 步) ==")
    for _, r in onset_df.iterrows():
        o = r["onset_step"]
        print(f"{r['layer']:<15} onset={'—' if pd.isna(o) else int(o)!s:<5} "
              f"init={r['initial_acc']:.3f} final={r['final_acc']:.3f} "
              f"max={r['max_step_acc']:.3f} present={int(r['present_steps'])}")
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
