#!/usr/bin/env python3
"""Chapter-5 one-sample calibration figure in the paper's vector style.

Reads the recorded one-step AdamW calibration summary for frozen SAE feature
1614 (12 questions x 4 rollout groups = 48 trials). Values are reproduced from
the archived experiment record; no raw group-level artifacts are reconstructed.
Run from the repository root with the same dependencies as
chapter5_attribution_figures.py.
"""

import json
from pathlib import Path

from reportlab.pdfbase import pdfmetrics

from paper_figure_style import BLUE, GRID, INK, RED, TEAL, PaperFigure

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "analysis_artifacts/chapter5_intervention_calibration/recorded_calibration.json"
OUTPUT = ROOT / "papers/beyond-reward-sparsity/figures/intervention_calibration"

ROLE_COLOR = {"positive": RED, "negative": BLUE, "norm": TEAL, "random": INK}
ROLE_LABEL = {"positive": "Positive source", "negative": "Negative control",
              "norm": "Norm-matched", "random": "Random control"}


def axes(fig, panel, box, xticks, yticks, xlim, ylim, xunit, yunit):
    left, bottom, width, height = box
    fig.register_panel(panel, box)
    xp = lambda x: left + (x - xlim[0]) / (xlim[1] - xlim[0]) * width
    yp = lambda y: bottom + (y - ylim[0]) / (ylim[1] - ylim[0]) * height
    for value, label in yticks:
        y = yp(value)
        fig.line(left, y, left + width, y, color=GRID, width=.45)
        fig.line(left - 2.2, y, left, y, width=.5)
        fig.text(left - 5, y - 2, label, size=6, anchor="end", bold=True, panel=panel)
    for value, label in xticks:
        x = xp(value)
        fig.line(x, bottom - 2.2, x, bottom, width=.5)
        fig.text(x, bottom - 12, label, size=6, anchor="middle", bold=True, panel=panel)
    if xunit:
        fig.scientific_label(left + width / 2, 29, xunit[0], exponent=xunit[1],
                             suffix=")", panel=panel)
    if yunit:
        fig.scientific_label(left - 22, bottom + height / 2, yunit[0], exponent=yunit[1],
                             suffix=")", panel=panel, rotation=90)
    return xp, yp


def main():
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = data["rows"]
    if len(rows) != 12 or data["trials"] != 48:
        raise ValueError("Expected 12 questions and 48 recorded trials")
    gl = data["group_level"]
    for row in rows:
        if not row["obs_min"] <= row["observed"] <= row["obs_max"]:
            raise ValueError(f"Recorded range inconsistent for {row['id']}")

    fig = PaperFigure(7.1, 2.6)
    lx = 150
    for role in ("positive", "negative", "norm", "random"):
        fig.marker(lx, 176, "o", ROLE_COLOR[role], size=2.6)
        fig.text(lx + 8, 173.5, ROLE_LABEL[role], size=6.5)
        lx += pdfmetrics.stringWidth(ROLE_LABEL[role], "PaperArial", 6.5) + 22

    # (a) screening score vs observed
    a = (50, 62, 126, 92)
    xpa, ypa = axes(fig, "screening", a,
                    [(x, str(x)) for x in (-12, -6, 0, 6)],
                    [(y, str(y)) for y in (-8, 0, 8)], (-13, 8.5), (-9, 12.5),
                    ("Screening score (×10", "-7"), ("Observed ΔF (×10", "-4"))
    fig.line(xpa(0), ypa(-9), xpa(0), ypa(12.5), dash=[2, 2], width=.55)
    fig.line(xpa(-13), ypa(0), xpa(8.5), ypa(0), dash=[2, 2], width=.55)
    for row in rows:
        fig.marker(xpa(row["screening"]), ypa(row["observed"]), "o", ROLE_COLOR[row["role"]], size=2.4)
    fig.rect(*a)
    fig.text(a[0] + a[2] / 2, a[1] + a[3] + 4, "Base-anchor screening",
             size=6, anchor="middle", panel="screening")
    fig.text(a[0] + a[2] / 2, 11,
             f"(a) Coarse ranking (Spearman {gl['screening_spearman']})",
             size=7.2, anchor="middle", panel="screening", role="caption")

    # (b) displacement prediction vs observed
    b = (210, 62, 126, 92)
    xpb, ypb = axes(fig, "predicted", b,
                    [(x, str(x)) for x in (-4, 0, 4, 8)],
                    [(y, str(y)) for y in (-8, 0, 8)], (-7, 9), (-9, 12.5),
                    ("Predicted ΔF (×10", "-4"), ("Observed ΔF (×10", "-4"))
    fig.line(xpb(-7), ypb(-7), xpb(9), ypb(9), dash=[2, 2], width=.55)
    for row in rows:
        fig.marker(xpb(row["predicted"]), ypb(row["observed"]), "o", ROLE_COLOR[row["role"]], size=2.4)
    fig.rect(*b)
    fig.text(b[0] + b[2] / 2, b[1] + b[3] + 4, "Realized displacement",
             size=6, anchor="middle", panel="predicted")
    fig.text(b[0] + b[2] / 2, 11,
             f"(b) One-step prediction (r = {gl['pearson']})",
             size=7.2, anchor="middle", panel="predicted", role="caption")

    # (c) per-question observed range
    c = (378, 62, 118, 92)
    left, bottom, width, height = c
    fig.register_panel("spread", c)
    xlim = (-28, 40)
    xpc = lambda x: left + (x - xlim[0]) / (xlim[1] - xlim[0]) * width
    ordered = sorted(rows, key=lambda r: r["observed"], reverse=True)
    n = len(ordered)
    for value, label in [(-20, "-20"), (0, "0"), (20, "20"), (40, "40")]:
        x = xpc(value)
        fig.line(x, bottom - 2.2, x, bottom, width=.5)
        fig.text(x, bottom - 12, label, size=6, anchor="middle", bold=True, panel="spread")
    fig.line(xpc(0), bottom, xpc(0), bottom + height, dash=[2, 2], width=.55)
    for i, row in enumerate(ordered):
        y = bottom + height * (n - 0.5 - i) / n
        color = ROLE_COLOR[row["role"]]
        fig.line(xpc(row["obs_min"]), y, xpc(row["obs_max"]), y, color=color, width=1.0)
        for end in (row["obs_min"], row["obs_max"]):
            fig.line(xpc(end), y - 2.0, xpc(end), y + 2.0, color=color, width=.7)
        fig.marker(xpc(row["observed"]), y, "o", color, size=2.1)
        fig.text(left - 5, y - 2, row["id"], size=5.5, anchor="end", panel="spread")
    fig.rect(*c)
    fig.scientific_label(left + width / 2, 29, "Observed ΔF (×10", exponent="-4",
                         suffix=")", panel="spread")
    fig.text(left + width / 2, 11, "(c) Variation across groups",
             size=7.2, anchor="middle", panel="spread", role="caption")

    fig.export(OUTPUT)


if __name__ == "__main__":
    main()
