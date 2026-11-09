#!/usr/bin/env python3
"""Plot the EXP-005a dynamics figure with Matplotlib."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import fontManager


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "analysis_artifacts" / "exp005a_3seeds"
OUT = HERE / "difficulty_signal_dynamics"
ARIAL = Path("/System/Library/Fonts/Supplemental/Arial.ttf")

ARMS = ("easy_only", "frontier_only", "hard_only")
LABELS = {
    "easy_only": "easy-only",
    "frontier_only": "frontier-only",
    "hard_only": "hard-only",
}
MATCHED = {
    "easy_only": "natural_size_matched_easy",
    "frontier_only": "natural_size_matched_frontier",
    "hard_only": "natural_size_matched_hard",
}
COLORS = {
    "easy_only": "#2A9D8F",
    "frontier_only": "#3B82F6",
    "hard_only": "#D1495B",
}
MARKERS = {"easy_only": "o", "frontier_only": "D", "hard_only": "X"}


def read_rows(name: str) -> list[dict[str, str]]:
    path = DATA / name
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_train() -> dict[str, dict[int, dict[str, list[tuple[int, float]]]]]:
    pooled = defaultdict(lambda: {"n": 0.0, "acc": 0.0, "nzadv": 0.0})
    for row in read_rows("train_layer_metrics.csv"):
        arm = row["arm"]
        if arm not in ARMS:
            continue
        key = arm, int(row["seed"]), int(row["step"])
        n = float(row["n"])
        pooled[key]["n"] += n
        pooled[key]["acc"] += float(row["acc"]) * n
        pooled[key]["nzadv"] += float(row["nzadv"]) * n

    result = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (arm, seed, step), values in sorted(pooled.items()):
        for metric in ("acc", "nzadv"):
            result[arm][seed][metric].append((step, values[metric] / values["n"]))
    return result


def load_gradients() -> dict[str, dict[int, list[tuple[int, float]]]]:
    result = defaultdict(lambda: defaultdict(list))
    for row in read_rows("gradient_buckets.csv"):
        if row["arm"] in ARMS and row["bucket"] == "all" and row["grad_norm_task"]:
            result[row["arm"]][int(row["seed"])].append(
                (int(row["step"]), float(row["grad_norm_task"]))
            )
    return result


def load_probe_delta() -> dict[str, dict[int, np.ndarray]]:
    layers = ("easy", "frontier-easy", "frontier-hard", "hard", "intractable")
    values = {}
    for row in read_rows("probe_summary.csv"):
        key = row["arm"], int(row["seed"]), int(row["step"]), row["difficulty_layer"]
        values[key] = float(row["acc"])
    result = defaultdict(dict)
    for arm in ARMS:
        for seed in (42, 43, 44):
            result[arm][seed] = np.asarray([
                100 * (values[arm, seed, 116, layer]
                       - values[MATCHED[arm], seed, 116, layer])
                for layer in layers
            ])
    return result


def centered_smooth(points: list[tuple[int, float]], window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    steps = np.asarray([step for step, _ in points], dtype=float)
    values = np.asarray([value for _, value in points], dtype=float)
    half = window // 2
    smoothed = np.asarray([
        values[max(0, i-half):min(len(values), i+half+1)].mean()
        for i in range(len(values))
    ])
    return steps, smoothed


def plot_curves(ax: plt.Axes, series, metric: str | None, *, smooth: bool,
                ylim: tuple[float, float], yticks: tuple[float, ...]) -> None:
    for arm in ARMS:
        curves = []
        for seed in (42, 43, 44):
            points = series[arm][seed] if metric is None else series[arm][seed][metric]
            if smooth:
                x, y = centered_smooth(points)
            else:
                x = np.asarray([step for step, _ in points], dtype=float)
                y = np.asarray([value for _, value in points], dtype=float)
            curves.append(y)
        stacked = np.stack(curves)
        average = stacked.mean(axis=0)
        ax.fill_between(x, stacked.min(axis=0), stacked.max(axis=0),
                        color=COLORS[arm], alpha=0.18, linewidth=0)
        ax.plot(x, average, color=COLORS[arm], lw=1.5, marker=MARKERS[arm],
                markersize=3, markevery=16 if smooth else 1,
                markeredgecolor="white", markeredgewidth=0.35, label=LABELS[arm])

    ax.set_xlim(0, 116)
    ax.set_xticks((0, 32, 64, 96, 116))
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xlabel("Trainer iteration")
    ax.set_axisbelow(True)
    ax.grid(True, color="#D9D9D9", lw=0.55, linestyle="-")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.6)
    ax.tick_params(width=0.5, length=2.2, colors="#202124")
    for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_fontweight("bold")


def plot_transfer(ax: plt.Axes, values: dict[str, dict[int, np.ndarray]]) -> None:
    x = np.arange(5)
    for arm in ARMS:
        stacked = np.stack([values[arm][seed] for seed in (42, 43, 44)])
        average = stacked.mean(axis=0)
        ax.fill_between(x, stacked.min(axis=0), stacked.max(axis=0),
                        color=COLORS[arm], alpha=0.18, linewidth=0)
        ax.plot(x, average, color=COLORS[arm], lw=1.5, marker=MARKERS[arm],
                markersize=4.3, markeredgecolor="white", markeredgewidth=0.35)
    ax.axhline(0, color="#333333", lw=0.6, linestyle=":")
    ax.set_xlim(-0.15, 4.15)
    ax.set_ylim(-7, 4.5)
    ax.set_yticks((-6, -3, 0, 3))
    ax.set_xticks(x, ("easy", "f-easy", "f-hard", "hard", "intractable"))
    ax.set_xlabel("Target reference difficulty")
    ax.set_ylabel("Accuracy difference (pp)")
    ax.set_axisbelow(True)
    ax.grid(True, color="#D9D9D9", lw=0.55, linestyle="-")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.6)
    ax.tick_params(axis="x", width=0.5, length=2.2, colors="#202124", labelsize=4.5)
    ax.tick_params(axis="y", width=0.5, length=2.2, colors="#202124", labelsize=5.4)
    for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_fontweight("bold")


def main() -> None:
    if not ARIAL.is_file():
        raise FileNotFoundError(f"Arial font not found: {ARIAL}")
    fontManager.addfont(str(ARIAL))
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 6.5,
        "axes.titlesize": 8,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.5,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6.5,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    train = load_train()
    gradients = load_gradients()
    transfer = load_probe_delta()

    fig, axes = plt.subplots(
        1, 4, figsize=(7.1, 2.15), dpi=400,
        gridspec_kw={"width_ratios": (1, 1, 1, 1.18)},
    )
    plot_curves(axes[0], train, "acc", smooth=True, ylim=(0, 1),
                yticks=(0, .25, .5, .75, 1))
    panel_captions = (
        "(a) Online success",
        "(b) Learning-signal availability",
        "(c) Task-gradient norm",
        "(d) Difficulty-conditioned generalization",
    )

    plot_curves(axes[1], train, "nzadv", smooth=True, ylim=(0, 1),
                yticks=(0, .25, .5, .75, 1))

    plot_curves(axes[2], gradients, None, smooth=False, ylim=(0, .20),
                yticks=(0, .05, .10, .15, .20))
    plot_transfer(axes[3], transfer)
    for ax, caption in zip(axes, panel_captions):
        ax.text(0.5, -0.35, caption, transform=ax.transAxes,
                ha="center", va="top", fontsize=7.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=3, frameon=False, handlelength=2.4, columnspacing=2.2,
               handletextpad=0.5)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.84, bottom=0.34, wspace=0.38)

    fig.savefig(OUT.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02, dpi=400)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02, dpi=400)
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
