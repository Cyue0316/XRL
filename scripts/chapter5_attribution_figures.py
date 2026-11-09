#!/usr/bin/env python3
"""Plot the recorded 429-question screening summary in the paper's style.

Reads JSON arrays embedded in the archived HTML without evaluating JavaScript.
Preserves the report's histogram bins and rounded extrema; no raw question
scores, optimizer calibrations, or training trajectories are reconstructed.
Run with the same dependencies as chapter3_readout_comparison_figure.py.
"""

import csv
import hashlib
import json
import math
import re
from pathlib import Path

from paper_figure_style import BLUE, GRID, RED, PaperFigure


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/experiments/math/exp006-mech-screen-report.html"
FIGURES = ROOT / "papers/beyond-reward-sparsity/figures"
DATA = ROOT / "analysis_artifacts/chapter5_attribution_screening"
COLORS = {"frontier-easy": BLUE, "frontier-hard": RED}


def load_summary():
    html = SOURCE.read_text(encoding="utf-8")
    edges = json.loads(re.search(r"var EDGES = (\[[^;]+\]);", html)[1])
    decoder = json.JSONDecoder()
    extremes = []
    for match in re.finditer(r"title: 'Top-5 [^']+', rows:\s*", html):
        rows, _ = decoder.raw_decode(html[match.end():])
        for sample, mean, std, difficulty in rows:
            extremes.append({"sample_id": sample, "mean": float(mean.replace("−", "-")),
                             "std": float(std), "difficulty": difficulty})
    records = []
    for key, name in (("easy", "frontier-easy"), ("hard", "frontier-hard")):
        counts = json.loads(re.search(rf"{key}: \{{ counts: (\[[^\]]+\])", html)[1])
        row = re.search(rf"<tr><td><span[^>]+></span>{name}</td>(.*?)</tr>", html, re.S)[1]
        cells = re.findall(r'<td class="num">([^<]+)</td>', row)
        n = int(cells[0])
        signs = [int(value.strip()) for value in cells[1].split("/")]
        record = dict(name=name, n=n, signs=signs, counts=counts,
                      mixed=float(cells[4]), reward=float(cells[5]))
        if sum(counts) != n or sum(signs) != n or len(counts) != len(edges) - 1:
            raise ValueError(f"Inconsistent archived summary for {name}")
        zero_edge = edges.index(0)
        if sum(counts[:zero_edge]) != signs[1] or sum(counts[zero_edge:]) != signs[0] + signs[2]:
            raise ValueError(f"Histogram and score-sign counts disagree for {name}")
        records.append(record)
    if sum(r["n"] for r in records) != 429 or len(extremes) != 10:
        raise ValueError("Expected 429 questions and 10 reported extrema")
    if any(not math.isfinite(r[k]) for r in extremes for k in ("mean", "std")):
        raise ValueError("Non-finite extreme score")
    return edges, records, extremes


def axes(fig, panel, box, xticks, yticks, xlim, ylim):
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
    return xp, yp


def screening(edges, records):
    fig = PaperFigure(7.1, 2.7)
    for i, (left, record) in enumerate(zip((40, 218), records)):
        panel = f"hist-{i}"
        box = (left, 66, 132, 100)
        xp, yp = axes(fig, panel, box,
                       [(x, str(x)) for x in (-16, -8, 0, 8)],
                       [(y, str(y)) for y in (0, 10, 20, 30, 40, 50)], (-16, 8), (0, 50))
        for lo, hi, count in zip(edges[:-1], edges[1:], record["counts"]):
            fig.rect(xp(lo) + .45, yp(0), xp(hi) - xp(lo) - .9,
                     yp(100 * count / record["n"]) - yp(0),
                     fill=COLORS[record["name"]], stroke=None)
        fig.line(xp(0), yp(0), xp(0), yp(50), width=.65, dash=[2, 2])
        fig.rect(*box)
        fig.text(left - 27, 116, "Questions (%)", rotation=90, anchor="middle", panel=panel)
        positive, negative, zero = record["signs"]
        sign_text = f"Positive {positive} / Negative {negative} / Zero {zero}"
        fig.text(left + 66, 177, sign_text, size=6, anchor="middle", panel=panel)
        fig.scientific_label(left + 66, 35, "Mean score (×10", exponent="-7", panel=panel)
        fig.text(left + 66, 12, f"({'ab'[i]}) {record['name'].capitalize()} (n = {record['n']})",
                 size=7.2, anchor="middle", panel=panel, role="caption")

    panel = "availability"
    box = (404, 66, 87, 100)
    xp, yp = axes(fig, panel, box, [(0, "f-easy"), (1, "f-hard")],
                   [(y, str(y)) for y in (0, 25, 50, 75, 100)], (-.55, 1.55), (0, 100))
    for i, record in enumerate(records):
        value = record["mixed"] * 100
        fig.rect(xp(i) - 11, yp(0), 22, yp(value) - yp(0),
                 fill=COLORS[record["name"]], stroke=None)
        fig.text(xp(i), yp(value) - 10, f"{value:.1f}", size=6.5,
                 bold=True, anchor="middle", panel=panel, color="#FFFFFF")
    fig.rect(*box)
    fig.text(375, 116, "Mixed groups (%)", rotation=90, anchor="middle", panel=panel)
    fig.text(447.5, 177, "4 groups × 8 responses / question", size=6, anchor="middle", panel=panel)
    fig.text(447.5, 35, "Source difficulty", anchor="middle", panel=panel)
    fig.text(447.5, 12, "(c) Signal availability", size=7.2, anchor="middle", panel=panel)
    fig.export(FIGURES / "feature_source_screening")


def variation(extremes):
    fig = PaperFigure(7.1, 2.8)
    for i, left in enumerate((65, 322)):
        panel = f"extremes-{i}"
        box = (left, 63, 168, 103)
        rows = extremes[i * 5:(i + 1) * 5]
        xp, yp = axes(fig, panel, box,
                       [(x, str(x)) for x in (-50, -30, -10, 10, 30)],
                       [], (-50, 30), (-.5, 4.5))
        fig.line(xp(0), 63, xp(0), 166, dash=[2, 2], width=.6)
        for j, row in enumerate(rows):
            y = yp(4 - j)
            fig.line(left, y, left + 168, y, color=GRID, width=.45)
            color = COLORS[row["difficulty"]]
            lower, upper = xp(row["mean"] - row["std"]), xp(row["mean"] + row["std"])
            fig.line(lower, y, upper, y, color=color, width=1.1)
            for end in (lower, upper):
                fig.line(end, y - 2.2, end, y + 2.2, color=color, width=.8)
            fig.marker(xp(row["mean"]), y, "o", color, size=2.5)
            fig.text(left - 6, y - 2, row["sample_id"].split(":")[-1][:8],
                     size=6, anchor="end", panel=panel)
        fig.rect(*box)
        fig.scientific_label(left + 84, 34, "Mean score ± group SD (×10", exponent="-7", panel=panel)
        fig.text(left + 84, 11, f"({'ab'[i]}) Five most {'positive' if i == 0 else 'negative'} sources",
                 size=7.2, anchor="middle", panel=panel, role="caption")
    for x, name in ((165, "frontier-easy"), (281, "frontier-hard")):
        fig.marker(x, 185, "o", COLORS[name], size=2.5)
        fig.text(x + 7, 183, name, size=6.5)
    fig.export(FIGURES / "feature_source_variation")


def save_data(edges, records, extremes):
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "histogram.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["difficulty", "lower_score", "upper_score", "count", "questions", "share"])
        for record in records:
            for lo, hi, n in zip(edges[:-1], edges[1:], record["counts"]):
                writer.writerow([record["name"], lo * 1e-7, hi * 1e-7, n, record["n"], n / record["n"]])
    with (DATA / "extremes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "difficulty", "mean_score", "group_score_sd", "groups"])
        for row in extremes:
            writer.writerow([row["sample_id"], row["difficulty"], row["mean"] * 1e-7, row["std"] * 1e-7, 4])
    metadata = {"source": str(SOURCE.relative_to(ROOT)),
                "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                "feature": 1614, "learning_rate": 1e-6, "groups_per_question": 4,
                "responses_per_group": 8, "loss_component": "total",
                "score": "isolated-group SGD prediction", "records": records,
                "precision": "Archived histogram counts; extrema rounded to 0.01 × 1e-7.",
                "uncertainty": "Extrema whiskers are sample SD across four groups, not confidence intervals.",
                "unavailable": ["independent optimizer calibration", "controlled training trajectories"]}
    (DATA / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    edges, records, extremes = load_summary()
    save_data(edges, records, extremes)
    screening(edges, records)
    variation(extremes)


if __name__ == "__main__":
    main()
