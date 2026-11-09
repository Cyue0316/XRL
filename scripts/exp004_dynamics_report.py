#!/usr/bin/env python3
"""EXP-004a difficulty-dynamics offline analysis → self-contained HTML report.

Reads the offline artifacts produced by the instrumented GRPO runs (per-step
rollout JSONL + difficulty-bucket gradient JSONL + validation dumps) and renders
a standalone HTML page (images embedded as base64 PNG) showing per-difficulty-layer
learning dynamics.

Usage
-----
    python3 scripts/exp004_dynamics_report.py \
        --seed-roots "42=/mnt/.../EXP-004a/analysis_artifacts" \
        --out /mnt/.../EXP-004a/reports/difficulty_dynamics_seed42.html

    python3 scripts/exp004_dynamics_report.py \
        --seed-roots "42=/mnt/.../EXP-004a/analysis_artifacts,43=/mnt/.../EXP-004a/seeds/seed43/analysis_artifacts,44=/mnt/.../EXP-004a/seeds/seed44/analysis_artifacts" \
        --out /mnt/.../EXP-004a/reports/difficulty_dynamics_3seeds.html

Artifact layout inside each seed root
-------------------------------------
    <root>/rollouts/train/<step>.jsonl          per-trajectory training metrics
    <root>/rollouts/validation/<step>.jsonl     per-sample validation metrics
    <root>/gradients/step=<step>/bucket_metrics.jsonl   per-bucket grad norms
"""

from __future__ import annotations

import argparse
import base64
import html as html_mod
import io
import json
import math
import re
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAYERS = ["intractable", "hard", "frontier-hard", "frontier-easy", "easy"]
LAYER_COLORS = {
    "intractable": "#8b0000",
    "hard": "#d62728",
    "frontier-hard": "#ff7f0e",
    "frontier-easy": "#1f77b4",
    "easy": "#2ca02c",
}
DIFF_LAYER_KEY = "difficulty_layer"
SCORE = "score"
STEP = "step"
# training-phase boundaries used for format-trap breakdown
PHASES = [(1, 20, "early(1-20)"), (21, 60, "mid(21-60)"), (61, 10**9, "late(61+)")]


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _derive_layer(p0):
    if p0 == 0:
        return "intractable"
    if p0 <= 0.2:
        return "hard"
    if p0 < 0.5:
        return "frontier-hard"
    if p0 < 0.8:
        return "frontier-easy"
    return "easy"


# --------------------------------------------------------------------------- #
# label-quality rescore (offline diagnosis of the flexible scorer)
# --------------------------------------------------------------------------- #
_FLEX_NUM_RE = re.compile(r"(\-?[0-9\.\,]+)")


def _flex_extract(solution_str: str) -> str | None:
    """Replicates gsm8k.extract_solution(method='flexible'): last bare number."""
    ans = _FLEX_NUM_RE.findall(solution_str)
    for a in reversed(ans):
        if a not in ("", "."):
            return a
    return None


def _normalize_number(x):
    """Strip formatting that the string-equality scorer misses: 1,000 / 18.00 / 5. / $."""
    if x is None:
        return None
    x = str(x).replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        f = float(x)
    except ValueError:
        return x
    return float(f)


def _num_eq(a, b) -> bool:
    fa, fb = _normalize_number(a), _normalize_number(b)
    if isinstance(fa, float) and isinstance(fb, float):
        return abs(fa - fb) < 1e-6
    return fa == fb and fa is not None


def load_ground_truth(train_parquet: Path) -> dict[int, str]:
    """original dataset row index -> ground-truth answer string."""
    df = pd.read_parquet(train_parquet, columns=["extra_info", "reward_model"])
    return {int(e["index"]): str(rm["ground_truth"]) for e, rm in zip(df["extra_info"], df["reward_model"])}


def _phase_of(step: int) -> str:
    for lo, hi, name in PHASES:
        if lo <= step <= hi:
            return name
    return PHASES[-1][2]


def _load_train_rows(root: Path, gt_by_index: dict[int, str] | None) -> tuple[pd.DataFrame, list[dict]]:
    """Streaming per-trajectory pass for label-quality diagnosis.

    Keeps only compact columns (no full output text) plus up to 3 trapped-output
    examples per layer. Empty when ``gt_by_index`` is None.
    """
    if gt_by_index is None:
        return pd.DataFrame(), []
    rows, trap_examples, trap_seen = [], [], {}
    for p in sorted(root.glob("rollouts/train/*.jsonl"), key=lambda x: int(x.stem)):
        step = int(p.stem)
        for line in p.open():
            r = json.loads(line)
            layer = r.get(DIFF_LAYER_KEY)
            if layer is None or str(layer) == "None":
                p0 = r.get("difficulty_raw_success_rate")
                if p0 is None:
                    continue
                layer = _derive_layer(float(p0))
            layer = str(layer)
            idx = r.get("index")
            gt = gt_by_index.get(int(idx)) if idx is not None else None
            score = float(r[SCORE])
            ext = _flex_extract(r["output"])
            trapped = bool(score == 0.0 and gt is not None and ext is not None and _num_eq(ext, gt))
            rescued = 1.0 if (score > 0 or trapped) else 0.0
            rows.append(
                {
                    STEP: step,
                    "layer": layer,
                    "sample_id": r.get("sample_id"),
                    "index": idx,
                    "score": score,
                    "rescued": rescued,
                    "trapped": trapped,
                    "phase": _phase_of(step),
                }
            )
            if trapped and trap_seen.get(layer, 0) < 3:
                trap_seen[layer] = trap_seen.get(layer, 0) + 1
                trap_examples.append(
                    {"layer": layer, "step": step, "index": idx, "gt": gt, "extracted": ext,
                     "tail": r["output"][-160:].replace("\n", " ")}
                )
    return pd.DataFrame(rows), trap_examples


def _load_train_steps(root: Path, derive_missing_layer: bool = True) -> pd.DataFrame:
    """Per-step group means over difficulty_layer (5 layers).

    ``derive_missing_layer`` back-fills the 5-layer label from
    ``difficulty_raw_success_rate`` for dumps written before ``difficulty_layer``
    was added to the rollout schema (smoke steps 1-8 of seed-42).
    """
    rows = []
    for p in sorted(root.glob("rollouts/train/*.jsonl"), key=lambda x: int(x.stem)):
        step = int(p.stem)
        batch = [json.loads(r) for r in p.open() if r.strip()]
        if not batch:
            continue
        df = pd.DataFrame(batch)
        if DIFF_LAYER_KEY not in df.columns:
            if derive_missing_layer:
                p0 = df.get("difficulty_raw_success_rate")
                if p0 is None:
                    raise KeyError(f"{p}: missing both {DIFF_LAYER_KEY} and difficulty_raw_success_rate")
                df[DIFF_LAYER_KEY] = [ _derive_layer(float(x)) for x in p0 ]
            else:
                raise KeyError(f"{p}: missing {DIFF_LAYER_KEY}")
        df[DIFF_LAYER_KEY] = df[DIFF_LAYER_KEY].astype(str)
        df["nonzero_advantage"] = (df["response_advantage_mean"].abs() > 1e-9).astype(int)
        g = (
            df.groupby(DIFF_LAYER_KEY, sort=True)
            .agg(
                acc=(SCORE, "mean"),
                entropy=("response_entropy", "mean"),
                advantage=("response_advantage_mean", "mean"),
                ref_kl=("response_reference_kl", "mean"),
                length=("response_token_count", "mean"),
                nonzero_adv=("nonzero_advantage", "mean"),
                n=(SCORE, "size"),
            )
            .reset_index()
        )
        g[STEP] = step
        rows.append(g)
    if not rows:
        return pd.DataFrame(columns=[DIFF_LAYER_KEY, STEP, "acc", "entropy", "advantage", "ref_kl", "length", "nonzero_adv", "n"])
    return pd.concat(rows, ignore_index=True)


def _load_gradients(root: Path) -> pd.DataFrame:
    """Per-step per-bucket component grad norms."""
    rows = []
    for d in sorted(root.glob("gradients/step=*/"), key=lambda x: int(x.name.split("=")[1])):
        step = int(d.name.split("=")[1])
        for line in (d / "bucket_metrics.jsonl").open():
            rec = json.loads(line)
            if rec.get("skipped"):
                continue
            am = rec.get("actor_metrics", {})
            rows.append(
                {
                    STEP: step,
                    "bucket": str(rec.get("bucket", "?")),
                    "n": int(rec.get("usable_sample_count", 0)),
                    "tokens": int(rec.get("response_token_count", 0) or 0),
                    "grad_total": am.get("actor/grad_norm/total", np.nan),
                    "grad_task": am.get("actor/grad_norm/task", np.nan),
                    "grad_kl": am.get("actor/grad_norm/kl", np.nan),
                    "loss_total": am.get("actor/loss/total", np.nan),
                    "loss_policy": am.get("actor/loss/policy", np.nan),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[STEP, "bucket", "n", "tokens", "grad_total", "grad_task", "grad_kl", "loss_total", "loss_policy"]
        )
    df = pd.DataFrame(rows)
    df[STEP] = df[STEP].astype(int)
    return df


def _load_validation(root: Path) -> pd.DataFrame:
    """Per-step greedy pass@1 + mean entropy on the held-out subset."""
    rows = []
    for p in sorted(root.glob("rollouts/validation/*.jsonl"), key=lambda x: int(x.stem)):
        step = int(p.stem)
        df = pd.DataFrame([json.loads(r) for r in p.open() if r.strip()])
        rows.append(
            {
                STEP: step,
                "pass1": float((df["score"] > 0).mean()),
                "entropy": float(df["entropys"].mean()),
                "n": int(len(df)),
            }
        )
    if not rows:
        return pd.DataFrame(columns=[STEP, "pass1", "entropy", "n"])
    return pd.DataFrame(rows)


def load_seed(root: Path, gt_by_index: dict[int, str] | None = None) -> dict:
    """Load all artifact streams for one seed root."""
    root = Path(root)
    missing = []
    for rel in ["rollouts/train", "gradients"]:
        if not (root / rel).exists():
            missing.append(rel)
    rows, trap_examples = _load_train_rows(root, gt_by_index)
    return {
        "root": root,
        "train": _load_train_steps(root),
        "grad": _load_gradients(root),
        "val": _load_validation(root),
        "rows": rows,
        "trap_examples": trap_examples,
        "missing": missing,
    }


# --------------------------------------------------------------------------- #
# cross-seed aggregation (mean ± seed-cluster bootstrap 95% CI)
# --------------------------------------------------------------------------- #
def _bootstrap_ci(vals: np.ndarray, n_iter: int = 2000, rng: int = 0) -> tuple[float, float, float]:
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    r = np.random.RandomState(rng)
    means = np.array([r.choice(vals, size=vals.size, replace=True).mean() for _ in range(n_iter)])
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aggregate_across_seeds(seeds: dict) -> pd.DataFrame:
    """Long-form: [seed, layer/step...] → per-layer per-step mean + CI columns."""
    rows = []
    for seed_label, src in seeds.items():
        t = src["train"]
        if t.empty:
            continue
        for (layer, step), g in t.groupby([DIFF_LAYER_KEY, STEP]):
            rows.append(
                {
                    "seed": seed_label,
                    "layer": layer,
                    "step": int(step),
                    "acc": float(g["acc"].mean()),
                    "entropy": float(g["entropy"].mean()),
                    "advantage": float(g["advantage"].mean()),
                    "ref_kl": float(g["ref_kl"].mean()),
                    "length": float(g["length"].mean()),
                    "nonzero_adv": float(g["nonzero_adv"].mean()),
                    "n": int(g["n"].sum()),
                }
            )
    agg = pd.DataFrame(rows)

    def _agg(group):
        out = {"step": int(group["step"].iloc[0]), "layer": group["layer"].iloc[0],
               "n_seeds": int(group["seed"].nunique()), "n_mean": float(group["n"].mean()), "n_total": int(group["n"].sum())}
        for col in ["acc", "entropy", "advantage", "ref_kl", "length", "nonzero_adv"]:
            m, lo, hi = _bootstrap_ci(group[col].to_numpy())
            out[f"{col}_mean"] = m
            out[f"{col}_ci_lo"] = lo
            out[f"{col}_ci_hi"] = hi
        return pd.Series(out)

    out = agg.groupby(["layer", "step"], sort=True).apply(_agg).reset_index(drop=True)
    return out


# --------------------------------------------------------------------------- #
# smoothing + learning-frontier onset
# --------------------------------------------------------------------------- #
def _smooth(series: pd.Series, window: int = 5) -> np.ndarray:
    return series.rolling(window, min_periods=1, center=True).mean().to_numpy()


def learning_frontier_onset(agg: pd.DataFrame, threshold: float = 0.5, window: int = 5, persist: int = 5) -> pd.DataFrame:
    """First step, per layer, where smoothed train accuracy reaches and stays at the threshold.

    ``persist`` guards against sporadic flips in tiny buckets (e.g. intractable,
    ~4 rollouts/step): the crossing only counts once the smoothed accuracy keeps
    >= threshold for ``persist`` consecutive steps.
    """
    recs = []
    for layer in LAYERS:
        sub = agg[agg["layer"] == layer].sort_values("step")
        if sub.empty:
            recs.append({"layer": layer, "onset_step": None, "final_acc": np.nan, "initial_acc": np.nan})
            continue
        smooth_acc = _smooth(sub["acc_mean"].reset_index(drop=True))
        steps = sub["step"].to_numpy()
        initial = float(sub["acc_mean"].iloc[0])
        final = float(sub["acc_mean"].iloc[-1])
        onset = None
        if len(smooth_acc) >= persist:
            ok = smooth_acc >= threshold
            for i in range(len(smooth_acc) - persist + 1):
                if ok[i : i + persist].all():
                    onset = int(steps[i])
                    break
        recs.append({"layer": layer, "onset_step": onset, "final_acc": final, "initial_acc": initial, "threshold": threshold})
    return pd.DataFrame(recs)


def build_trap_table(rows: pd.DataFrame) -> pd.DataFrame:
    """score-0 outputs whose extracted number equals GT after normalization, per layer x phase."""
    failed = rows[rows["score"] == 0]
    out = []
    for layer in LAYERS:
        rec = {"layer": layer}
        sub_l = failed[failed["layer"] == layer]
        rec["score-0 outputs"] = int(len(sub_l))
        rec["trapped (all)"] = int(sub_l["trapped"].sum())
        for _, _, ph in PHASES:
            sub = sub_l[sub_l["phase"] == ph]
            rec[ph] = f"{int(sub['trapped'].sum())}/{len(sub)} ({100*sub['trapped'].sum()/max(len(sub),1):.0f}%)"
        out.append(rec)
    return pd.DataFrame(out)


def build_flip_table(rows: pd.DataFrame, gt_by_index: dict[int, str]) -> pd.DataFrame:
    """Per unique intractable prompt seen in training: appearance step, official and rescued group acc."""
    intr = rows[rows["layer"] == "intractable"]
    if intr.empty:
        return pd.DataFrame()
    g = (
        intr.groupby(["sample_id", STEP, "index"])
        .agg(n=("score", "size"), acc=("score", "mean"), rescued=("rescued", "mean"),
             trapped=("trapped", "sum"))
        .reset_index()
        .sort_values(STEP)
    )
    g["gt"] = g["index"].map(lambda i: gt_by_index.get(int(i), "?") if pd.notna(i) else "?")
    return g


# --------------------------------------------------------------------------- #
# charts
# --------------------------------------------------------------------------- #
def _fig_png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode("ascii")
    plt.close(fig)
    return data


def chart_train_dynamics(agg: pd.DataFrame, metric: str, ylabel: str, title: str) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for layer in LAYERS:
        sub = agg[agg["layer"] == layer].sort_values("step")
        if sub.empty:
            continue
        x = sub["step"].to_numpy()
        mean = _smooth(sub[f"{metric}_mean"].reset_index(drop=True))
        ci_lo = sub[f"{metric}_ci_lo"].to_numpy()
        ci_hi = sub[f"{metric}_ci_hi"].to_numpy()
        ax.plot(x, mean, color=LAYER_COLORS[layer], lw=1.6, label=layer)
        if not np.isnan(ci_lo).all():
            ax.fill_between(x, ci_lo, ci_hi, color=LAYER_COLORS[layer], alpha=0.15)
    ax.set_xlabel("global step (train)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    return _fig_png(fig)


def chart_grad_norms(seed_srcs: dict, title: str) -> str:
    fig, axes = plt.subplots(1, len(seed_srcs), figsize=(5.2 * max(1, len(seed_srcs)), 4.2), squeeze=False)
    for idx, (seed_label, src) in enumerate(seed_srcs.items()):
        ax = axes[0][idx]
        g = src["grad"]
        if g.empty:
            ax.set_title(f"seed {seed_label}: no data")
            continue
        for bucket in ["all"] + LAYERS:
            sub = g[g["bucket"] == bucket].sort_values(STEP)
            if sub.empty:
                continue
            ax.plot(
                sub[STEP], sub["grad_total"],
                marker=".", ms=4, lw=1.4, color=LAYER_COLORS.get(bucket, "#555555"), label=bucket.replace("-", "."),
            )
        ax.set_title(f"seed {seed_label}")
        ax.set_xlabel("gradient-analysis step")
        ax.set_ylabel("grad_norm / total")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=3)
    fig.suptitle(title, y=1.03, fontsize=12)
    return _fig_png(fig)


def chart_validation(all_seeds: dict, agg_val: pd.DataFrame, title: str) -> str:
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for seed_label, src in all_seeds.items():
        v = src["val"]
        if v.empty:
            continue
        ax.plot(v[STEP], v["pass1"], marker="o", ms=4, lw=1.3, label=f"seed {seed_label}")
    if not agg_val.empty:
        x = agg_val["step"]
        ax.fill_between(x, agg_val["pass1_ci_lo"], agg_val["pass1_ci_hi"], color="#666666", alpha=0.2, label="seed-cluster 95% CI")
        ax.plot(x, agg_val["pass1_mean"], color="black", lw=2, label="mean across seeds")
    ax.set_xlabel("global step")
    ax.set_ylabel("greedy pass@1 (held-out subset, n=128)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return _fig_png(fig)


def chart_sample_heatmap(agg: pd.DataFrame, title: str) -> str:
    pivot = agg.pivot_table(index="layer", columns="step", values="n_mean", aggfunc="mean")
    pivot = pivot.reindex([l for l in LAYERS if l in pivot.index])
    fig, ax = plt.subplots(figsize=(10, 2.6))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xlabel("global step")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("mean samples / step / layer (per seed)")
    return _fig_png(fig)


def chart_official_vs_rescued(rows: pd.DataFrame, title: str) -> str:
    """Per-layer small multiples: official flexible score vs normalized rescore.

    The gap between the two curves is the label-noise floor induced by the
    last-number string-equality scorer (trailing '.00', thousands separators,
    trailing period).
    """
    fig, axes = plt.subplots(1, len(LAYERS), figsize=(3.1 * len(LAYERS), 3.2), sharex=True)
    for i, layer in enumerate(LAYERS):
        ax = axes[i]
        sub = rows[rows["layer"] == layer]
        if sub.empty:
            ax.set_title(f"{layer}\n(no data)", fontsize=9)
            continue
        g = sub.groupby(STEP).agg(off=("score", "mean"), res=("rescued", "mean")).reset_index().sort_values(STEP)
        off = _smooth(g["off"]); res = _smooth(g["res"])
        ax.plot(g[STEP], res, color="#7b2cbf", lw=1.6, label="rescued (normalized)")
        ax.plot(g[STEP], off, color=LAYER_COLORS[layer], lw=1.6, label="official (flexible)")
        ax.fill_between(g[STEP].to_numpy(), off, res, color="#7b2cbf", alpha=0.18)
        ax.set_title(layer, fontsize=9, color=LAYER_COLORS[layer])
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.03, 1.03)
        if i == 0:
            ax.set_ylabel("train rollout acc (5-step smoothed)")
        ax.tick_params(labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=8)
    fig.suptitle(title, y=1.04, fontsize=12)
    return _fig_png(fig)


def chart_intr_group_timeline(rows: pd.DataFrame, title: str) -> str:
    """Every intractable group appearance: (step, group acc), size ∝ rollouts.

    Groups above 0 are 'flips' — prompts whose mix@k label was c=0/1024 under the
    base policy but which the training policy scores on. Marker colour flags whether
    the group also contained format-trapped (correct-value, bad-format) failures.
    """
    intr = rows[rows["layer"] == "intractable"]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    if intr.empty:
        ax.set_title(title + " — no intractable rows")
        return _fig_png(fig)
    g = (
        intr.groupby([STEP, "sample_id"])
        .agg(acc=("score", "mean"), rescued=("rescued", "mean"), n=("score", "size"),
             trapped_any=("trapped", "max"))
        .reset_index()
    )
    rng = np.random.RandomState(0)
    jitter = rng.uniform(-0.035, 0.035, size=len(g))
    for trapped_any, color, label in [(False, "#d62728", "all official failures clean (truly unsolved)"),
                                      (True, "#8b0000", "group contains format-trapped failure")]:
        sub = g[g["trapped_any"] == trapped_any]
        ax.scatter(sub[STEP], sub["acc"] + jitter[: len(sub)], s=sub["n"] * 7,
                   color=color, alpha=0.75, edgecolor="white", lw=0.4, label=label, zorder=3)
    # rescued acc per appearance (hollow markers)
    ax.scatter(g[STEP], g["rescued"], s=g["n"] * 3, facecolor="none", edgecolor="#7b2cbf",
               lw=0.8, alpha=0.6, label="rescued acc (normalized)", zorder=2)
    pres = intr.groupby(STEP).agg(acc=("score", "mean")).reset_index().sort_values(STEP)
    ax.plot(pres[STEP], _smooth(pres["acc"], 7), color="#d62728", lw=1.8, label="per-step mean (7-step smooth)")
    ax.axhline(0.5, color="#888888", ls=":", lw=1)
    ax.set_xlabel("global step (train)")
    ax.set_ylabel("group rollout acc")
    ax.set_ylim(-0.08, 1.08)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    return _fig_png(fig)


# --------------------------------------------------------------------------- #
# HTML rendering
# --------------------------------------------------------------------------- #
CSS = """
body{font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;margin:0;background:#0f1117;color:#e6e6e6;line-height:1.5}
.wrap{max-width:1180px;margin:0 auto;padding:28px 22px 80px}
h1{font-size:22px;margin:0 0 4px}
h2{font-size:16px;margin:32px 0 10px;border-bottom:1px solid #2a2e3a;padding-bottom:6px}
h3{font-size:13px;margin:18px 0 6px;color:#9aa4c0}
.meta{color:#9aa4c0;font-size:12.5px;margin:0 0 6px}
.warn{background:#3a2510;border:1px solid #77501a;color:#ffd9a0;padding:8px 12px;border-radius:6px;font-size:12.5px;margin:10px 0}
.card{background:#171a23;border:1px solid #262b38;border-radius:10px;padding:14px 16px;margin:12px 0}
img{max-width:100%;height:auto;border-radius:6px}
table{border-collapse:collapse;font-size:12.5px;width:100%}
th,td{border:1px solid #2a2e3a;padding:5px 9px;text-align:right}
th{background:#20242f;color:#c7cede}
td:first-child{text-align:left}
.bucket-0{color:#ff8c8c}.bucket-1{color:#ff9e9e}.bucket-2{color:#ffc57a}.bucket-3{color:#8bc4ff}.bucket-4{color:#7de0a5}
"""


def _table_from_rows(headers: list[str], rows: Iterable[list], layer_col: int | None = 0) -> str:
    body = []
    for r in rows:
        cells = []
        for c, v in enumerate(r):
            cls = ""
            if layer_col is not None and c == layer_col and v in LAYERS:
                cls = f" bucket-{LAYERS.index(v)}"
            cells.append(f"<td class='{cls}'>{v}</td>" if v is not None else "<td>—</td>")
        body.append("".join(cells))
    return (
        "<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr></thead><tbody>"
        + "".join(f"<tr>{b}</tr>" for b in body) + "</tbody></table>"
    )


def render_html(title: str, seed_roots: list[tuple[str, str]], pieces: list[str], notes: list[str]) -> str:
    head = "".join(p for p in pieces)
    notes_html = "".join(f"<div class='warn'>⚠️ {n}</div>" for n in notes)
    return f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>{title}</h1>
<p class="meta">EXP-004a · GSM8K natural full · GRPO · Qwen2.5-Math-1.5B base · reward=flexible · 算法/训练配置见 experiment-index</p>
<p class="meta">seed roots: {", ".join(f"{l}={p}" for l, p in seed_roots)}</p>
{notes_html}
{head}
</div></body></html>"""


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_seed_roots(spec: str) -> list[tuple[str, str]]:
    out = []
    for item in spec.split(","):
        label, root = item.split("=", 1)
        out.append((label.strip(), root.strip()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed-roots", required=True, help='comma list "42=/root,43=/root"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="EXP-004a 难度动态离线分析")
    ap.add_argument("--train-parquet", default=None,
                    help="train parquet with reward_model.ground_truth + extra_info.index; "
                         "enables the label-quality rescore sections")
    ap.add_argument("--lw-rollout-max-step", type=int, default=0, help="cap train dynamics plot x-range (0 = full)")
    args = ap.parse_args()

    gt_by_index = load_ground_truth(Path(args.train_parquet)) if args.train_parquet else None

    specs = parse_seed_roots(args.seed_roots)
    all_seeds: dict[str, dict] = {}
    notes = []
    for label, root in specs:
        src = load_seed(Path(root), gt_by_index)
        if src["missing"]:
            notes.append(f"seed {label}: 缺失 {', '.join(src['missing'])}，该 stream 已跳过")
        all_seeds[label] = src

    train_agg = aggregate_across_seeds(all_seeds)
    notes.append(
        "seed 仅控制 dataloader prompt shuffle 顺序；vLLM rollout 采样为随机。无全局 torch seed，模型初始化跨 seed 相同。"
    )
    notes.append(
        "分桶梯度为 analysis-only（skip_optimizer_step），record 在 <root>/gradients/step=*/bucket_metrics.jsonl；"
        "'all' 为全 batch，其余为 difficulty_layer 5 层；样本<8 的桶被跳过（记录为 skipped）。"
    )

    # validation pass@1 aggregated
    val_rows = []
    for label, src in all_seeds.items():
        for _, r in src["val"].iterrows():
            val_rows.append(dict(step=int(r[STEP]), pass1=float(r["pass1"]), seed=label))
    val_df = pd.DataFrame(val_rows)
    agg_val = pd.DataFrame()
    if not val_df.empty:
        ag = []
        for step, g in val_df.groupby("step"):
            m, lo, hi = _bootstrap_ci(g["pass1"].to_numpy())
            ag.append(dict(step=int(step), pass1_mean=m, pass1_ci_lo=lo, pass1_ci_hi=hi, n_seeds=int(g["seed"].nunique())))
        agg_val = pd.DataFrame(ag)

    pieces: list[str] = []

    # --- 1. train reward/accuracy dynamics ---
    pieces.append("<h2>1. 训练动态：各难度层 reward/accuracy（按 train step）</h2>")
    pieces.append("<div class='card'>")
    pieces.append(f"<img src='data:image/png;base64,{chart_train_dynamics(train_agg, 'acc', 'train rollout accuracy', 'Per-step train rollout accuracy by difficulty_layer')}'>")
    pieces.append("</div>")

    # --- 2. validation trajectory ---
    pieces.append("<h2>2. 固定 held-out 验证 pass@1 轨迹</h2>")
    pieces.append("<div class='card'>")
    pieces.append(f"<img src='data:image/png;base64,{chart_validation(all_seeds, agg_val, 'Greedy pass@1 per checkpoint')}'>")
    pieces.append("</div>")

    # --- 3. entropy / advantage / length by layer ---
    pieces.append("<h2>3. 各难度层在线可学习性相关指标</h2>")
    pieces.append("<div class='card'>")
    pieces.append("<h3>response entropy（逐 step 平均，5 步平滑）</h3>")
    pieces.append(f"<img src='data:image/png;base64,{chart_train_dynamics(train_agg, 'entropy', 'entropy mean', 'Response entropy by layer')}'>")
    pieces.append("<h3>advantage mean（逐 step）</h3>")
    pieces.append(f"<img src='data:image/png;base64,{chart_train_dynamics(train_agg, 'advantage', 'advantage mean', 'Advantage mean by layer')}'>")
    pieces.append("<h3>response length（逐 step）</h3>")
    pieces.append(f"<img src='data:image/png;base64,{chart_train_dynamics(train_agg, 'length', 'response tokens', 'Response length by layer')}'>")
    pieces.append("<h3>nonzero-advantage fraction（逐 step）</h3>")
    pieces.append(f"<img src='data:image/png;base64,{chart_train_dynamics(train_agg, 'nonzero_adv', 'frac. non-zero advantage', 'Fraction of rollouts with non-zero advantage')}'>")
    pieces.append("</div>")

    # --- 4. gradient by difficulty bucket ---
    pieces.append("<h2>4. difficulty 分桶梯度 norm（analysis-only）</h2>")
    pieces.append("<div class='card'>")
    pieces.append(f"<img src='data:image/png;base64,{chart_grad_norms(all_seeds, 'grad_norm/total by bucket')}'>")
    pieces.append("</div>")

    # --- 5. learning-frontier onset table ---
    pieces.append("<h2>5. 各难度层进入学习前沿的 onset</h2>")
    pieces.append("<div class='card'>")
    onset = learning_frontier_onset(train_agg)
    # sparse-layer presence stats, so '最终 acc' 不被误读（intractable 最后出现步的 acc≠全程最好水平）
    pres = (
        train_agg.groupby("layer")
        .agg(present_steps=("step", "nunique"), max_step_acc=("acc_mean", "max"), mean_step_acc=("acc_mean", "mean"))
        .reindex(LAYERS)
    )
    rows = []
    for _, r in onset.iterrows():
        o = r["onset_step"]
        if o is None or (isinstance(o, float) and math.isnan(o)):
            o_str = "—（无持续 ≥0.5）"
        else:
            o_str = f"步 {int(o)}"
        layer = r["layer"]
        p = pres.loc[layer] if layer in pres.index else None
        rows.append([
            layer, o_str,
            f"{r['initial_acc']:.3f}",
            f"{r['final_acc']:.3f}",
            int(p["present_steps"]) if p is not None and not pd.isna(p["present_steps"]) else 0,
            f"{p['max_step_acc']:.3f}" if p is not None and not pd.isna(p["max_step_acc"]) else "—",
        ])
    pieces.append(_table_from_rows(
        ["难度层", "smoothed acc ≥ 0.5 的 onset 步", "初始 acc", "最后出现步 acc", "出现步数", "最大单步 acc"], rows))
    pieces.append(
        "<p class='meta'>注：intractable 为稀疏层（63/7,473，每步约 0–3 个 group），"
        "“最后出现步 acc”只是它最后一次被采到时的 group 均值，不代表全程最好水平；其动态见 §8 专项诊断。</p>")
    pieces.append("</div>")

    # --- 6. coverage ---
    pieces.append("<h2>6. 每步每层样本量（覆盖核查）</h2>")
    pieces.append("<div class='card'>")
    pieces.append(f"<img src='data:image/png;base64,{chart_sample_heatmap(train_agg, 'samples/step/layer (train)')}'>")
    pieces.append("</div>")

    # --- 7. per-seed aggregate tables (train dynamics reduced) ---
    pieces.append("<h2>7. 每 seed 汇总</h2>")
    for label, src in all_seeds.items():
        t = src["train"]
        v = src["val"]
        if t.empty:
            continue
        ts = t.sort_values([DIFF_LAYER_KEY, STEP])
        t_agg = ts.groupby(DIFF_LAYER_KEY).agg(
            n=("n", "sum"), acc_init=("acc", "first"), acc_final=("acc", "last"),
        )
        rows = [
            [layer,
             int(t_agg.loc[layer, "n"]),
             f"{t_agg.loc[layer, 'acc_init']:.3f}",
             f"{t_agg.loc[layer, 'acc_final']:.3f}"]
            for layer in LAYERS if layer in t_agg.index
        ]
        val_pass = f"{v['pass1'].iloc[-1]:.3f}" if not v.empty else "—"
        pieces.append("<div class='card'>")
        pieces.append(f"<h3>seed {label}（val pass@1 = {val_pass}）</h3>")
        pieces.append(_table_from_rows(["难度层", "rollout 样本数", "初始 acc", "最终 acc"], rows))
        pieces.append("</div>")

    # --- 8. label-quality diagnosis (intractable flips + format traps) ---
    rows_all = [src["rows"] for src in all_seeds.values() if not src["rows"].empty]
    if rows_all:
        rows_df = pd.concat(rows_all, ignore_index=True)
        flips = build_flip_table(rows_df, gt_by_index)
        ever = int((flips.groupby("sample_id")["acc"].max() > 0).sum()) if not flips.empty else 0
        seen = int(flips["sample_id"].nunique()) if not flips.empty else 0
        rescued_ever = int((flips.groupby("sample_id")["rescued"].max() > 0).sum()) if not flips.empty else 0
        trap_examples = [e for src in all_seeds.values() for e in src["trap_examples"]]

        pieces.append("<h2>8. 难度标签质量诊断：intractable 为什么训练后产生 reward/acc</h2>")
        pieces.append("<div class='card'>")
        pieces.append(
            "<p><b>口径确认</b>：EXP-001b selection 与 EXP-004a 训练同为 flexible 打分"
            "（代码侧 main_selection2→main_selection3 均 <code>method=\"flexible\"</code>；"
            "经验判别：用 base policy 在 step 1–8 的 4,096 条训练 rollout 重打分，strict 命中 <b>0/4096</b>——"
            "base policy 从不写 <code>#### N</code>。若 selection 用 strict，全量 7,473 题都会是 c=0，"
            "与 mix_summary 实测分布（intractable 仅 0.84%）矛盾。strict 可排除）。</p>"
            "<p><b>机制结论（三层叠加）</b>："
            "① <b>标签噪声（主因）</b>：flexible = 「最后一个数字与 GT 字符串相等」。base policy 对金额/度量题习惯输出 "
            "<code>\\boxed{17.00} / $18.00 / 15,400 / 5.</code>，字符串不等 → 判 0，c=0 不代表不可解；"
            "② <b>采样不对称（放大器）</b>：selection 用 <code>T=0.7 / top-k=20 / top-p=0.8</code> 截断采样，"
            "训练用 <code>T=1.0 / top-k=-1 / top-p=1</code> 全采样。截断可把「裸整数答案」次模态的 token 路径直接截零"
            "（如 <code>\\boxed{17</code> 之后 <code>.</code> 概率 &gt;0.8 时 <code>}</code> 被 top-p 砍掉），"
            "把 selection 侧 flexible 成功率从 ~10% 压到字面 0；"
            "③ <b>RL 格式塑形 + 能力提升（时间维度）</b>：reward 奖励裸整数/\\boxed{N} 格式，几十步内各层格式陷阱率趋 0，"
            "val pass@1 0.633→0.891——越晚被采到的伪 intractable 题得分率越高（step 36 起翻转频现，单组 acc 最高 1.0）。"
            "另有约一半 intractable 题（多步大钱数为主）全程未解，标签真实。</p>")
        pieces.append(
            f"<p>本 seed 训练中出现的 intractable prompt：<b>{seen}</b>/63 个（每个约被采到 1 次 ×8 rollout）；"
            f"其中 <b>{ever}</b> 个曾有 ≥1 条 official score=1（{100*ever/max(seen,1):.0f}%），"
            f"归一化重打分后为 <b>{rescued_ever}</b> 个（{100*rescued_ever/max(seen,1):.0f}%）。"
            "抽查翻转样本（Ray 食品杂货、Rachel 小费、Zach 账单等）均为逐步推理正确、\\boxed{} 答案正确，非 reward hacking。</p>")
        pieces.append(f"<img src='data:image/png;base64,{chart_intr_group_timeline(rows_df, 'Intractable group-level flip timeline (one marker = one prompt appearance)')}'>")
        pieces.append("</div>")

        pieces.append("<div class='card'>")
        pieces.append("<h3>8.1 official（flexible 字符串相等） vs rescued（数值归一化） acc</h3>")
        pieces.append(
            "<p class='meta'>紫色带 = 被 scorer 格式陷阱吞掉的正确回答比例（下界估计：仅计提取值归一化后等于 GT 的 score-0 输出）。</p>")
        pieces.append(f"<img src='data:image/png;base64,{chart_official_vs_rescued(rows_df, 'official vs rescued train acc by layer')}'>")
        tt = build_trap_table(rows_df)
        pieces.append(_table_from_rows(
            ["难度层", "score-0 输出数", "格式陷阱总数"] + [ph for _, _, ph in PHASES],
            ([r["layer"], r["score-0 outputs"], r["trapped (all)"]] + [r[ph] for _, _, ph in PHASES]
             for _, r in tt.iterrows())))
        pieces.append(
            "<p class='meta'>读法：早/中期 intractable 的 score-0 输出里 28%/35% 其实是数值正确、仅格式不符"
            "（.00 / 千分位 / 句点）。晚期各层陷阱率趋 0，唯独 intractable 残留 7%——这些题极少拿到 reward，"
            "格式行为未被塑形，陷阱自我维持。</p>")
        pieces.append("</div>")

        if trap_examples:
            pieces.append("<div class='card'>")
            pieces.append("<h3>8.2 格式陷阱实例（score=0 但数值正确）</h3>")
            pieces.append(_table_from_rows(
                ["层", "step", "index", "GT", "提取值", "输出结尾"],
                [[e["layer"], e["step"], e["index"], e["gt"], e["extracted"],
                  f"<code>{html_mod.escape(e['tail'])}</code>"]
                 for e in trap_examples]))
            pieces.append("</div>")

        if not flips.empty:
            pieces.append("<div class='card'>")
            pieces.append("<h3>8.3 intractable 逐 prompt 翻转明细（按出现 step 排序）</h3>")
            pieces.append(_table_from_rows(
                ["step", "index", "GT", "组 acc(official)", "组 acc(rescued)", "n", "组内陷阱数"],
                [[int(r[STEP]), int(r["index"]), r["gt"], f"{r['acc']:.3f}", f"{r['rescued']:.3f}",
                  int(r["n"]), int(r["trapped"])]
                 for _, r in flips.iterrows()]))
            pieces.append("</div>")
    elif gt_by_index is None:
        notes.append("未提供 --train-parquet，§8 标签质量诊断已跳过。")

    html = render_html(args.title, specs, pieces, notes)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size/1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())