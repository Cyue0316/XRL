#!/usr/bin/env python3
"""Render the measured output/SAE readout comparison from committed CSVs.

Run with Python, NumPy, ReportLab, and pypdfium2 installed:
    python3 scripts/chapter3_readout_comparison_figure.py

The script uses only the eight measured changes at eta=1e-3 in each CSV;
it does not run a model or replace measurements with linear predictions.
"""

import csv
import math
from pathlib import Path

import numpy as np

from paper_figure_style import GRID, PaperFigure, heat_color


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis_artifacts/chapter3_minimal_transfer"
OUTPUT = ROOT / "papers/beyond-reward-sparsity/figures/readout_comparison"
SOURCES = ("hard", "frontier-hard")
PROBES = ("hard", "frontier-hard", "frontier-easy", "easy")
FEATURES = (725, 156, 112, 1681)
LABELS = ("hard", "f-hard", "f-easy", "easy")
FIGURE_WIDTH, FIGURE_HEIGHT = 7.1, 2.1
AXIS_SIZE, TICK_SIZE, TITLE_SIZE, CAPTION_SIZE = 9, 8, 9.5, 10


def measured_rows(path, *, feature_readout=False):
    """Validate a complete, unique source/probe grid before plotting."""
    required = {
        "actual_delta", "source_difficulty", "probe_difficulty",
        "step_factor", "learning_rate", "group_id", "response_id",
    }
    if feature_readout:
        required.add("feature")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing fields {sorted(missing)}")
        rows = list(reader)

    selected = {}
    for row in rows:
        factor = float(row["step_factor"])
        if not math.isfinite(factor):
            raise ValueError(f"{path}: non-finite step factor")
        if factor != 1.0 or row["source_difficulty"] not in SOURCES:
            continue
        key = (row["source_difficulty"], row["probe_difficulty"])
        if key in selected:
            raise ValueError(f"{path}: duplicate measured pair {key}")
        if key[1] not in PROBES:
            raise ValueError(f"{path}: unexpected probe {key[1]}")
        value, rate = float(row["actual_delta"]), float(row["learning_rate"])
        if not math.isfinite(value) or not math.isfinite(rate):
            raise ValueError(f"{path}: non-finite measurement or learning rate")
        if not math.isclose(rate, 1e-3, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{path}: expected eta=1e-3, found {rate}")
        if feature_readout and int(row["feature"]) != FEATURES[PROBES.index(key[1])]:
            raise ValueError(f"{path}: unexpected feature for {key[1]}")
        selected[key] = row

    expected = {(source, probe) for source in SOURCES for probe in PROBES}
    if set(selected) != expected:
        raise ValueError(f"{path}: incomplete measured grid; missing {expected - set(selected)}")
    matrix = np.array([
        [float(selected[source, probe]["actual_delta"]) for probe in PROBES]
        for source in SOURCES
    ])
    return matrix, selected


def draw_panel(figure, left, values, title, readout, *, panel, feature=False):
    """Draw independently scaled, zero-centered measured changes in 1e-5."""
    bottom, width, height = 62, 178, 64
    cell_width, cell_height = width / 4, height / 2
    figure.register_panel(panel, (left, bottom, width, height))
    scaled = values * 1e5
    limit = math.ceil(float(np.max(np.abs(scaled))))
    for row in range(2):
        for column in range(4):
            value = scaled[row, column]
            x, y = left + column * cell_width, bottom + (1 - row) * cell_height
            figure.rect(x, y, cell_width, cell_height, fill=heat_color(value, limit), stroke=GRID, width=.55)
            figure.text(x + cell_width / 2, y + cell_height / 2 - 3, f"{value:+.2f}",
                        size=8.5, anchor="middle", panel=panel,
                        role="cell", color="#FFFFFF" if value > 0.8 * limit else "#202124")
    figure.rect(left, bottom, width, height)
    for row, name in enumerate(("hard", "f-hard")):
        y = bottom + (1.5 - row) * cell_height
        figure.line(left - 2.2, y, left, y, width=.5)
        figure.text(left - 5, y - 2.8, name, size=TICK_SIZE, bold=True,
                    anchor="end", panel=panel, role="tick")
    if not feature:
        figure.text(13, bottom + height / 2, "Source group", size=AXIS_SIZE, rotation=90,
                    anchor="middle", panel=panel)
    for column, text in enumerate(LABELS):
        x = left + (column + .5) * cell_width
        figure.line(x, bottom - 2.2, x, bottom, width=.5)
        figure.text(x, 50, text, size=TICK_SIZE, bold=True, anchor="middle", panel=panel, role="tick")
        if feature:
            figure.text(x, 39, f"#{FEATURES[column]}", size=7.5, anchor="middle", panel=panel)
    xlabel = "Fixed probe response / SAE feature" if feature else "Fixed probe response"
    figure.text(left + width / 2, 26, xlabel, size=AXIS_SIZE, anchor="middle", panel=panel)
    figure.text(left + width / 2, 8, title, size=CAPTION_SIZE, anchor="middle", panel=panel, role="caption")
    figure.scientific_label(left + width / 2, 135, f"{readout} (×10", size=TITLE_SIZE, panel=panel)
    bar_left = left + width + 7
    for index in range(128):
        value = -limit + 2 * limit * (index + 0.5) / 128
        figure.rect(bar_left, bottom + index * .5, 5, .51,
                    fill=heat_color(value, limit), stroke=None)
    figure.rect(bar_left, bottom, 5, height)
    for value in (-limit, 0, limit):
        y = bottom + (value + limit) / (2 * limit) * height
        figure.line(bar_left + 5, y, bar_left + 7.2, y, width=.5)
        figure.text(bar_left + 10, y - 2.8, str(value), size=TICK_SIZE,
                    bold=True, panel=panel, role="tick")


def main():
    output, output_rows = measured_rows(DATA / "calibration.csv")
    feature, feature_rows = measured_rows(DATA / "sae_bridge/bridge.csv", feature_readout=True)
    for key in output_rows:
        for field in ("group_id", "response_id"):
            if output_rows[key][field] != feature_rows[key][field]:
                raise ValueError(f"Mismatched {field} between readouts for {key}")

    figure = PaperFigure(FIGURE_WIDTH, FIGURE_HEIGHT)
    draw_panel(
        figure, 52, output, "(a) Output change", "ΔY", panel="output",
    )
    draw_panel(
        figure, 294, feature, "(b) Frozen-feature change", "ΔF", panel="feature", feature=True,
    )
    figure.export(OUTPUT)
    print("Actual output deltas (x1e-5):", (output * 1e5).tolist())
    print("Actual SAE deltas (x1e-5):", (feature * 1e5).tolist())


if __name__ == "__main__":
    main()
