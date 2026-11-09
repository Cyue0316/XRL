#!/usr/bin/env python3
"""Publication-style (ggplot2) figure for the chapter-3 local transfer example.

Reads an existing run directory produced by ``chapter3_transfer_example.py run``
(never recomputes anything) and renders the four panels with ggplot2
aesthetics at conference font sizes:

  (a) PG signal S per source group, annotated with reward successes;
  (b) signed effective transfer kappa heat map (source x probe);
  (c) predicted change I_lin at eta, annotated in units of 1e-5;
  (d) independent step check: implemented prediction vs measured change.

Usage:
  python3 scripts/chapter3_figure_ggplot.py \
      --run /path/to/run_eta1e-3_8gpu \
      --output /path/to/figure_dir
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- ggplot2 theme
PANEL_BG = "#EBEBEB"
GRID = "white"
TEXT = "#222222"
SPINE = "#BBBBBB"
ACCENT = "#619CFF"      # ggplot2 hue blue
HEAT_CMAP = "RdBu_r"
DIAG = "#555555"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.0,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 6.0,
    "axes.facecolor": PANEL_BG,
    "axes.edgecolor": SPINE,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "mathtext.fontset": "dejavusans",
})


def tidy(axis, *, grid_x=True, grid_y=True):
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.grid(axis="x", visible=grid_x)
    axis.grid(axis="y", visible=grid_y)
    axis.tick_params(length=0)


def load_run(run):
    with open(run / "report.json") as fh:
        report = json.load(fh)
    def rows(name):
        with open(run / name) as fh:
            return list(csv.DictReader(fh))
    return report, rows("sources.csv"), rows("calibration.csv")


def heat(axis, matrix, labels, *, title, unit="", fmt="{:.1f}", ylabels=True):
    """ggplot geom_tile style heat map with annotated cells."""
    n = len(labels)
    masked = np.ma.masked_invalid(matrix)
    finite = np.asarray(matrix, dtype=float)
    finite = finite[np.isfinite(finite)]
    scale = max(float(np.max(np.abs(finite))) if finite.size else 0.0, 1e-30)
    image = axis.imshow(masked, cmap=HEAT_CMAP, vmin=-scale, vmax=scale,
                        interpolation="nearest", aspect="equal")
    axis.set_facecolor(PANEL_BG)
    # white tile borders like geom_tile(colour="white")
    for edge in np.arange(-0.5, n, 1.0):
        axis.axhline(edge, color="white", linewidth=1.2, zorder=3)
        axis.axvline(edge, color="white", linewidth=1.2, zorder=3)
    axis.grid(False)
    axis.set_xticks(range(n), labels=labels)
    axis.set_yticks(range(n), labels=labels if ylabels else [""] * n)
    axis.tick_params(length=0)
    axis.set_xticklabels(labels, rotation=35, ha="right", rotation_mode="anchor")
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title(title, pad=6, loc="left", fontweight="bold")
    threshold = 0.55 * scale
    for i in range(n):
        for j in range(n):
            value = matrix[i, j]
            if not np.isfinite(value):
                axis.text(j, i, "N/A", ha="center", va="center", fontsize=5.5, color="#888888")
                continue
            color = "white" if abs(value) > threshold else TEXT
            axis.text(j, i, fmt.format(value), ha="center", va="center",
                      fontsize=5.6, color=color, zorder=4)
    if unit:
        axis.text(1.0, 1.04, unit, transform=axis.transAxes, ha="right",
                  fontsize=5.5, color="#555555")
    return image


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--run", required=True, type=Path, help="existing run directory with report.json/CSVs")
    args.add_argument("--output", required=True, type=Path, help="new directory for the rendered figure")
    args.add_argument("--dpi", type=int, default=450)
    parsed = args.parse_args()

    report, sources, calibration = load_run(parsed.run)
    count = len(report["sources"])
    labels = [s["difficulty"].replace("frontier-", "frontier-\n").capitalize().replace("\n", "\n")
              for s in report["sources"]]
    flat = [s["difficulty"].capitalize() for s in report["sources"]]

    kappa = np.array([[p["kappa"] if p["kappa"] is not None else np.nan for p in report["pairs"]
                       if p["source_difficulty"] == s["difficulty"]] for s in report["sources"]], dtype=float)
    # pairs are stored per source in probe order; re-derive row/col order from difficulty lists
    probe_order = []
    for p in report["pairs"]:
        if p["probe_difficulty"] not in probe_order:
            probe_order.append(p["probe_difficulty"])
    source_order = [s["difficulty"] for s in report["sources"]]
    def matrix_of(key, scale=1.0):
        out = np.full((len(source_order), len(probe_order)), np.nan)
        for p in report["pairs"]:
            value = p[key]
            if value is not None:
                out[source_order.index(p["source_difficulty"]), probe_order.index(p["probe_difficulty"])] = value * scale
        return out
    kappa = matrix_of("kappa")
    predicted = matrix_of("predicted_delta", scale=1e5)  # annotate in 1e-5 units

    # Explicit layout in inches: constrained_layout misbehaves with equal-aspect
    # heat maps in a 1x4 row, so rectangles are computed by hand.
    FW, FH = 7.2, 2.45
    AX_H = 1.55
    BOT = 0.66
    figure = plt.figure(figsize=(FW, FH))

    def place(left_in, width_in):
        return figure.add_axes([left_in / FW, BOT / FH, width_in / FW, AX_H / FH])

    ax_a = place(0.62, 0.93)
    ax_b = place(2.00, 1.42)
    ax_c = place(3.90, 1.42)
    ax_d = place(6.02, 1.05)
    cax_b = figure.add_axes([(2.00 + 1.46) / FW, BOT / FH, 0.045 / FW, AX_H / FH])
    cax_c = figure.add_axes([(3.90 + 1.46) / FW, BOT / FH, 0.045 / FW, AX_H / FH])

    # (a) PG signal -----------------------------------------------------------
    ax = ax_a
    svals = [s["S"] for s in report["sources"]]
    ypos = np.arange(count)[::-1]
    ax.barh(ypos, svals, height=0.62, color=ACCENT, edgecolor="none", zorder=3)
    for y, s in zip(ypos, report["sources"]):
        ax.text(s["S"] + max(svals) * 0.025, y, f'{s["reward_successes"]}/8',
                va="center", ha="left", fontsize=5.6, color="#333333", zorder=4)
    ax.text(max(svals) * 1.10, count - 0.5 + 0.42, "succ.", ha="center", va="bottom",
            fontsize=5.5, color="#555555")
    ax.set_yticks(ypos, flat)
    ax.set_xlim(0, max(svals) * 1.24)
    ax.set_ylim(-0.55, count - 0.5 + 0.75)
    tidy(ax, grid_y=False)
    ax.set_xlabel(r"$S_x=\|\mathcal{G}_x\|_2$")
    ax.set_title("(a) PG signal", loc="left", fontweight="bold", pad=5)

    # (b) kappa / (c) predicted change ---------------------------------------
    im_b = heat(ax_b, kappa, flat, title="(b) Signed transfer " + r"$\kappa_{x,r}$", fmt="{:.1f}")
    im_c = heat(ax_c, predicted, flat,
                title="(c) Predicted " + r"$I^{\mathrm{lin}}_{x,r}$" + " at $\eta$ (" + r"$\times 10^{-5}$" + ")",
                fmt="{:.1f}", ylabels=False)
    for ax, cax, im in ((ax_b, cax_b, im_b), (ax_c, cax_c, im_c)):
        ax.set_xlabel("fixed probe response", labelpad=2)
        bar = figure.colorbar(im, cax=cax)
        bar.ax.tick_params(labelsize=5.5, length=0, pad=1.5)
        bar.outline.set_visible(False)
        bar.set_ticks([im.norm.vmin, 0, im.norm.vmax])
        bar.ax.set_yticklabels([f"{im.norm.vmin:.1f}", "0", f"{im.norm.vmax:.1f}"])

    # (d) independent step check ----------------------------------------------
    ax = ax_d
    markers = {1.0: ("o", r"$\eta$"), 0.5: ("^", r"$\eta/2$")}
    for factor, (marker, label) in markers.items():
        rows = [r for r in calibration if float(r["step_factor"]) == factor]
        ax.scatter([float(r["implemented_delta_prediction"]) * 1e5 for r in rows],
                   [float(r["actual_delta"]) * 1e5 for r in rows],
                   marker=marker, s=12, label=label, zorder=4,
                   edgecolor="white", linewidth=0.4)
    values = [abs(float(v)) * 1e5 for r in calibration
              for v in (r["implemented_delta_prediction"], r["actual_delta"])]
    lim = max(max(values), 1e-12) * 1.15
    ax.plot([-lim, lim], [-lim, lim], "--", color=DIAG, linewidth=0.8, zorder=3)
    resolved = sum(r["resolved"] == "True" for r in calibration)
    agreed = sum(r["sign_agree"] == "True" for r in calibration)
    ax.text(0.05, 0.95, f"resolved {resolved}/{len(calibration)}\nsign {agreed}/{resolved}",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.4, color="#333333",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=SPINE, linewidth=0.6))
    tidy(ax)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("predicted " + r"$\Delta Y_r$" + " (" + r"$\times 10^{-5}$" + ")", labelpad=2)
    ax.set_ylabel("measured " + r"$\Delta Y_r$", labelpad=1)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor=SPINE,
              borderpad=0.35, handletextpad=0.2, borderaxespad=0.15, labelspacing=0.25)
    ax.set_title("(d) Step check", loc="left", fontweight="bold", pad=5)

    parsed.output.mkdir(parents=True, exist_ok=False)
    for ext in ("png", "pdf", "svg"):
        figure.savefig(parsed.output / f"transfer_example_ggplot.{ext}", dpi=parsed.dpi)
    print(f"wrote {parsed.output}/transfer_example_ggplot.{{png,pdf,svg}}")


if __name__ == "__main__":
    main()
