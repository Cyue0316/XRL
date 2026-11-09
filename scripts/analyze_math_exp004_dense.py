#!/usr/bin/env python3
"""EXP-004-math dense-eval analysis: 58-ckpt val curves + per-sample onset dynamics.

Inputs (seed42 analysis_artifacts)
----------------------------------
    dense_validation/<step>.jsonl          offline per-sample eval (steps 1..58)
    rollouts/validation/<step>.jsonl       training-loop anchors (0,1,2,10,...,58)
    rollouts/train/<step>.jsonl            per-trajectory train metrics (1..58)

Outputs (under --out-dir)
-------------------------
    dense_validation_summary.csv           per-step per-source pass@1
    sample_onset.csv                       per-sample first-stable-correct step etc.
    fig_curves.png / fig_onset_hist.png / fig_churn.png / fig_train_layers.png
    summary printed to stdout (for the experiment doc)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCES = [
    ("HuggingFaceH4/MATH-500", "MATH-500"),
    ("HuggingFaceH4/aime_2024", "AIME24"),
    ("AI-MO/aimo-validation-amc", "AMC"),
    ("math-ai/minervamath", "MinervaMath"),
    ("math-ai/olympiadbench", "OlympiadBench"),
]
SRC_SHORT = dict(SOURCES)
LAYERS = ["intractable", "hard", "frontier-hard", "frontier-easy", "easy"]
LAYER_COLORS = {
    "intractable": "#8b0000",
    "hard": "#d62728",
    "frontier-hard": "#ff7f0e",
    "frontier-easy": "#1f77b4",
    "easy": "#2ca02c",
}


def load_jsonl(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_correctness_matrix(dense_dir: Path, anchor0: Path):
    """Returns (correct df [sample × step, incl. step 0], meta df)."""
    rows = load_jsonl(anchor0)
    meta = pd.DataFrame(
        {
            "sample_id": [r["sample_id"] for r in rows],
            "data_source": [r["data_source"] for r in rows],
            "index": [int(r["index"]) for r in rows],
        }
    )
    correct = pd.DataFrame({"sample_id": meta["sample_id"]})
    correct[0] = [1.0 if r["score"] > 0 else 0.0 for r in rows]
    for p in sorted(dense_dir.glob("*.jsonl"), key=lambda x: int(x.stem)):
        step = int(p.stem)
        m = {r["sample_id"]: (1.0 if r["score"] > 0 else 0.0) for r in load_jsonl(p)}
        correct[step] = correct["sample_id"].map(m)
    step_cols = sorted(c for c in correct.columns if c != "sample_id")
    correct = correct[["sample_id"] + step_cols]
    return correct, meta


def per_step_summary(correct: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    steps = [c for c in correct.columns if c != "sample_id"]
    m = correct.merge(meta, on="sample_id")
    out = {"step": steps, "overall": [correct[s].mean() for s in steps]}
    for src, short in SOURCES:
        sub = m[m["data_source"] == src]
        out[short] = [sub[s].mean() for s in steps]
    return pd.DataFrame(out)


def stable_onsets(correct: pd.DataFrame, stay_frac: float = 0.8):
    """First step t with correct[t]==1 and mean(correct[t:]) >= stay_frac.

    Returns per-sample dict with onset_step (None = never stably correct),
    plus overall correctness stats.
    """
    steps = np.array([c for c in correct.columns if c != "sample_id"])
    X = correct[steps].to_numpy()
    n_steps = len(steps)
    recs = []
    for i in range(len(correct)):
        row = X[i]
        onset = None
        for j in range(n_steps):
            if row[j] == 1 and row[j:].mean() >= stay_frac:
                onset = int(steps[j])
                break
        recs.append(
            {
                "onset_step": onset,
                "mean_correct": float(row.mean()),
                "correct_step0": bool(row[0] == 1),
                "correct_final": bool(row[-1] == 1),
                "flips": int(np.abs(np.diff(row)).sum()),
            }
        )
    return pd.DataFrame(recs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts-root",
                    default="/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/EXP-004-math/seeds/seed42/analysis_artifacts")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    root = Path(args.artifacts_root)
    out_dir = Path(args.out_dir) if args.out_dir else root / "reports" / "dense_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    dense_dir = root / "dense_validation"
    n_dense = len(list(dense_dir.glob("*.jsonl")))
    print(f"dense steps found: {n_dense}")

    correct, meta = build_correctness_matrix(dense_dir, root / "rollouts" / "validation" / "0.jsonl")
    summ = per_step_summary(correct, meta)
    summ.to_csv(out_dir / "dense_validation_summary.csv", index=False)

    # training-loop anchors for overlay
    anchor_steps, anchor_overall = [], []
    anchor_by_src: dict[str, list] = {short: [] for _, short in SOURCES}
    for p in sorted((root / "rollouts" / "validation").glob("*.jsonl"), key=lambda x: int(x.stem)):
        rows = load_jsonl(p)
        df = pd.DataFrame(rows)
        df["c"] = (df["score"] > 0).astype(float)
        anchor_steps.append(int(p.stem))
        anchor_overall.append(df["c"].mean())
        for src, short in SOURCES:
            anchor_by_src[short].append(df[df["data_source"] == src]["c"].mean())

    # ---- fig 1: curves ----
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
    panels = [("overall", "Overall (n=1557)")] + [(s, f"{s} (n={n})") for s, n in
             [("MATH-500", 500), ("AIME24", 30), ("AMC", 83), ("MinervaMath", 272), ("OlympiadBench", 672)]]
    for ax, (col, title) in zip(axes.flat, panels):
        ax.plot(summ["step"], summ[col], lw=1.4, color="#1f77b4", label="dense offline (TP1)")
        if col == "overall":
            ax.plot(anchor_steps, anchor_overall, "o", ms=5, color="#d62728", label="training-loop anchor (TP8)")
        else:
            ax.plot(anchor_steps, anchor_by_src[col], "o", ms=5, color="#d62728")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("EXP-004-math seed42: greedy pass@1 per checkpoint (step 0 = base)", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_curves.png", dpi=130)
    plt.close(fig)

    # ---- per-sample onset ----
    on = stable_onsets(correct)
    on["data_source"] = meta["data_source"].map(SRC_SHORT)
    on.to_csv(out_dir / "sample_onset.csv", index=False)

    learned = on[(~on["correct_step0"]) & on["onset_step"].notna()]
    lost = on[on["correct_step0"] & ~on["correct_final"]]
    never = on[on["onset_step"].isna() & ~on["correct_step0"]]
    always = on[on["correct_step0"] & (on["onset_step"] == 0)]
    unstable = on[(on["onset_step"].notna()) & (on["mean_correct"] < 0.9) & (~on["correct_step0"])]

    fig, ax = plt.subplots(figsize=(9, 4))
    src_order = [s for _, s in SOURCES]
    bottoms = np.zeros(58)
    bins = np.arange(1, 60) - 0.5
    for src in src_order:
        vals = learned[learned["data_source"] == src]["onset_step"].to_numpy()
        h, _ = np.histogram(vals, bins=bins)
        ax.bar(np.arange(1, 59), h, bottom=bottoms, label=src, width=0.9)
        bottoms += h
    ax.set_xlabel("first stably-correct step (onset)")
    ax.set_ylabel("# samples")
    ax.set_title(f"Per-sample onset of stable correctness (n learned = {len(learned)})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_onset_hist.png", dpi=130)
    plt.close(fig)

    # ---- churn ----
    steps = [c for c in correct.columns if c != "sample_id"]
    X = correct[steps].to_numpy()
    churn = np.abs(np.diff(X, axis=1)).mean(axis=0)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(steps[1:], churn, lw=1.4, color="#7b2cbf")
    ax.set_xlabel("step")
    ax.set_ylabel("flip rate vs previous step")
    ax.set_title("Per-step sample churn (greedy): eval noise floor ≈ training-loop TP8 vs offline TP1 gap (~0.06)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_churn.png", dpi=130)
    plt.close(fig)

    # ---- train-side difficulty layer dynamics ----
    train_rows = []
    for p in sorted((root / "rollouts" / "train").glob("*.jsonl"), key=lambda x: int(x.stem)):
        step = int(p.stem)
        df = pd.DataFrame(load_jsonl(p))
        if "difficulty_layer" not in df.columns:
            continue
        df["nonzero_adv"] = (df["response_advantage_mean"].abs() > 1e-9).astype(float)
        g = df.groupby("difficulty_layer").agg(acc=("score", "mean"), nzadv=("nonzero_adv", "mean"),
                                               length=("response_token_count", "mean"), n=("score", "size"))
        g["step"] = step
        train_rows.append(g.reset_index())
    if train_rows:
        tdf = pd.concat(train_rows, ignore_index=True)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        for layer in LAYERS:
            sub = tdf[tdf["difficulty_layer"] == layer].sort_values("step")
            if sub.empty:
                continue
            sm = sub["acc"].rolling(5, min_periods=1, center=True).mean()
            axes[0].plot(sub["step"], sm, color=LAYER_COLORS[layer], lw=1.4, label=layer)
            sm2 = sub["nzadv"].rolling(5, min_periods=1, center=True).mean()
            axes[1].plot(sub["step"], sm2, color=LAYER_COLORS[layer], lw=1.4, label=layer)
        axes[0].set_title("train rollout acc by difficulty_layer (5-step smooth)")
        axes[1].set_title("nonzero-advantage fraction by layer")
        for ax in axes:
            ax.set_xlabel("step"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_train_layers.png", dpi=130)
        plt.close(fig)

    # ---- printed summary for the doc ----
    s = summ.set_index("step")
    print("\n== per-step overall pass@1 (selected) ==")
    for st in [0, 1, 2, 5, 10, 20, 30, 40, 50, 58]:
        if st in s.index:
            r = s.loc[st]
            print(f"step {st:>2}: overall {r['overall']:.4f} | MATH-500 {r['MATH-500']:.3f} "
                  f"AIME {r['AIME24']:.3f} AMC {r['AMC']:.3f} Minerva {r['MinervaMath']:.3f} Olymp {r['OlympiadBench']:.3f}")
    print("\n== sample categories ==")
    print(f"always correct (from step 0): {len(always)}")
    print(f"learned (stable onset > 0):   {len(learned)}  (median onset {learned['onset_step'].median()})")
    print(f"  of which unstable (<0.9 mean correct): {len(unstable)}")
    print(f"lost (correct@0, wrong@58):   {len(lost)}")
    print(f"never stably correct:         {len(never)}")
    print("\n== onset by test set ==")
    print(learned.groupby("data_source")["onset_step"].agg(["count", "median", "mean"]).round(2))
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
