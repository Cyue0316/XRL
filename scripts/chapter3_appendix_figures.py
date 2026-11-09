#!/usr/bin/env python3
"""Render the appendix diagnostics with the paper's shared figure style.

Run ``python3 scripts/chapter3_appendix_figures.py``. This script reads only
committed CSVs, checks the complete source/probe grids, and writes the two
paper figures. It does not run models or modify experimental artifacts.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from paper_figure_style import BLUE, GRID, INK, RED, TEAL, PaperFigure, heat_color


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis_artifacts/chapter3_minimal_transfer"
OUTPUT = ROOT / "papers/beyond-reward-sparsity/figures"
LEVELS = ("hard", "frontier-hard", "frontier-easy", "easy")
SHORT_LABELS = ("hard", "f-hard", "f-easy", "easy")
SOURCES = LEVELS[:2]
FACTORS = (1.0, 0.5)
STEP_STYLES = ((1.0, BLUE, "o", "η = 10"), (0.5, TEAL, "D", "η/2"))


def read_rows(name: str, required: set[str]) -> list[dict[str, str]]:
    """Read one fixed repository artifact, with explicit schema validation."""
    with (DATA / name).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{name}: missing fields {sorted(missing)}")
        return list(reader)


def number(row: dict[str, str], field: str) -> float:
    value = float(row[field])
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {field}: {row[field]}")
    return value


def load_sources() -> dict[str, dict[str, str]]:
    rows = read_rows("sources.csv", {"difficulty", "S", "reward_successes", "responses"})
    if len(rows) != 4 or {r["difficulty"] for r in rows} != set(LEVELS):
        raise ValueError("Expected exactly four unique source levels")
    for row in rows:
        signal, successes, responses = (number(row, key) for key in
                                        ("S", "reward_successes", "responses"))
        if signal <= 0 or responses != 8 or not 0 <= successes <= responses:
            raise ValueError("Unexpected source-group signal or response count")
    return {row["difficulty"]: row for row in rows}


def load_pairs() -> dict[tuple[str, str], dict[str, str]]:
    rows = read_rows("pairs.csv", {"source_difficulty", "probe_difficulty", "S", "kappa", "predicted_delta"})
    selected = {(r["source_difficulty"], r["probe_difficulty"]): r for r in rows}
    expected = {(source, probe) for source in LEVELS for probe in LEVELS}
    if len(rows) != 16 or set(selected) != expected:
        raise ValueError("Expected a unique, complete 4 x 4 prediction grid")
    for row in rows:
        signal, kappa, prediction = (number(row, key) for key in ("S", "kappa", "predicted_delta"))
        if not math.isclose(prediction, 1e-3 * signal * kappa, rel_tol=1e-10, abs_tol=1e-15):
            raise ValueError("Prediction no longer matches eta S kappa at eta=1e-3")
    return selected


def load_calibration(name: str) -> list[dict[str, str]]:
    rows = read_rows(name, {"source_difficulty", "probe_difficulty", "step_factor", "learning_rate",
                            "implemented_delta_prediction", "actual_delta"})
    expected = {(source, probe, factor) for source in SOURCES for probe in LEVELS for factor in FACTORS}
    seen = set()
    for row in rows:
        factor = number(row, "step_factor")
        key = row["source_difficulty"], row["probe_difficulty"], factor
        if key in seen:
            raise ValueError(f"{name}: duplicate calibration {key}")
        seen.add(key)
        number(row, "implemented_delta_prediction")
        number(row, "actual_delta")
        if not math.isclose(number(row, "learning_rate"), 1e-3 * factor, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{name}: inconsistent learning rate")
    if len(rows) != 16 or seen != expected:
        raise ValueError(f"{name}: expected 8 source/probe pairs at each of two step sizes")
    return rows


def caption(figure: PaperFigure, x: float, y: float, text: str, panel: str) -> None:
    figure.text(x, y, text, size=7.2, anchor="middle", panel=panel, role="caption")


def source_signal(figure: PaperFigure, rows: dict[str, dict[str, str]]) -> None:
    panel = "a"
    x, y, width, height = 53, 270, 164, 136
    figure.register_panel(panel, (x, y, width, height))
    for value in (0, 2, 4, 6, 8, 10):
        yp = y + value / 10 * height
        figure.line(x, yp, x + width, yp, color=GRID, width=0.55)
        figure.line(x - 2.2, yp, x, yp, width=0.5)
        figure.text(x - 5, yp - 2, str(value), size=6, bold=True, anchor="end", panel=panel, role="tick")
    for index, (level, label, color) in enumerate(zip(LEVELS, SHORT_LABELS, (RED, BLUE, BLUE, TEAL))):
        cx = x + (index + 0.5) * width / 4
        bar_height = number(rows[level], "S") * 1e3 / 10 * height
        figure.rect(cx - 11, y, 22, bar_height, fill=color, stroke="#FFFFFF", width=0.35)
        successes = int(number(rows[level], "reward_successes"))
        figure.text(cx, y + bar_height + 4, f"{successes}/8", size=6.5, anchor="middle", panel=panel, role="annotation")
        figure.line(cx, y, cx, y - 2.2, width=0.5)
        figure.text(cx, y - 11, label, size=6, bold=True, anchor="middle", panel=panel, role="tick")
    figure.rect(x, y, width, height, fill=None)
    figure.text(x + width / 2, y - 24, "Source difficulty", anchor="middle", panel=panel)
    figure.scientific_label(17, y + height / 2, "PG signal norm, S (×10", exponent="-3",
                            anchor="middle", rotation=90, panel=panel)
    caption(figure, x + width / 2, y - 44, "(a) PG signal and successes", panel)


def colorbar(figure: PaperFigure, x: float, y: float, height: float, limit: float, panel: str) -> None:
    width, steps = 7, 100
    for index in range(steps):
        value = (2 * (index + 0.5) / steps - 1) * limit
        figure.rect(x, y + index * height / steps, width, height / steps + 0.05,
                    fill=heat_color(value, limit), stroke=None, width=0)
    figure.rect(x, y, width, height, fill=None)
    for value in (-limit, 0, limit):
        yp = y + (value / limit + 1) * height / 2
        figure.line(x + width, yp, x + width + 2.2, yp, width=0.5)
        figure.text(x + width + 5, yp - 2, f"{value:g}", size=6, bold=True, panel=panel, role="tick")


def heatmap(figure: PaperFigure, rows: dict[tuple[str, str], dict[str, str]], *,
            panel: str, x: float, y: float, field: str, scale: float, text: str) -> None:
    width = height = 136
    limit = 10
    figure.register_panel(panel, (x, y, width, height))
    for row_index, source in enumerate(LEVELS):
        cy = y + height - (row_index + 0.5) * height / 4
        figure.line(x - 2.2, cy, x, cy, width=0.5)
        figure.text(x - 5, cy - 2, SHORT_LABELS[row_index], size=6, bold=True,
                    anchor="end", panel=panel, role="tick")
        for column_index, probe in enumerate(LEVELS):
            cx = x + (column_index + 0.5) * width / 4
            value = number(rows[source, probe], field) * scale
            if abs(value) > limit:
                raise ValueError("Heatmap limits would saturate a plotted value")
            figure.rect(cx - width / 8, cy - height / 8, width / 4, height / 4,
                        fill=heat_color(value, limit), stroke=GRID, width=0.55)
            figure.text(cx, cy - 2.2, f"{value:+.2f}", size=6.5, anchor="middle",
                        color="#FFFFFF" if value > 0.8 * limit else INK, panel=panel, role="cell")
    for index, label in enumerate(SHORT_LABELS):
        cx = x + (index + 0.5) * width / 4
        figure.line(cx, y, cx, y - 2.2, width=0.5)
        figure.text(cx, y - 11, label, size=6, bold=True, anchor="middle", panel=panel, role="tick")
    figure.rect(x, y, width, height, fill=None)
    figure.text(x + width / 2, y - 24, "Observation difficulty", anchor="middle", panel=panel)
    figure.text(x - 40, y + height / 2, "Source difficulty", anchor="middle", rotation=90, panel=panel)
    colorbar(figure, x + width + 8, y, height, limit, panel)
    if field == "predicted_delta":
        figure.scientific_label(x + width / 2, y - 44, text, size=7.2, panel=panel)
    else:
        caption(figure, x + width / 2, y - 44, text, panel)


def scatter(figure: PaperFigure, rows: list[dict[str, str]], *, panel: str,
            x: float, y: float, size: float, limit: float, ticks: tuple[float, ...],
            readout: str, panel_caption: str | None = None) -> None:
    figure.register_panel(panel, (x, y, size, size))

    def coordinate(value: float) -> float:
        return (value / limit + 1) * size / 2

    for value in ticks:
        offset = coordinate(value)
        figure.line(x, y + offset, x + size, y + offset, color=GRID, width=0.55)
        figure.line(x + offset, y, x + offset, y + size, color=GRID, width=0.55)
        figure.line(x - 2.2, y + offset, x, y + offset, width=0.5)
        figure.line(x + offset, y - 2.2, x + offset, y, width=0.5)
        figure.text(x - 5, y + offset - 2, f"{value:g}", size=6, bold=True,
                    anchor="end", panel=panel, role="tick")
        figure.text(x + offset, y - 11, f"{value:g}", size=6, bold=True,
                    anchor="middle", panel=panel, role="tick")
    figure.line(x, y + size / 2, x + size, y + size / 2, color="#333333", width=0.6, dash=[1, 2])
    figure.line(x + size / 2, y, x + size / 2, y + size, color="#333333", width=0.6, dash=[1, 2])
    figure.line(x, y, x + size, y + size, color=INK, width=0.8, dash=[2, 2])
    for factor, color, kind, label in STEP_STYLES:
        selected = [r for r in rows if number(r, "step_factor") == factor]
        if len(selected) != 8:
            raise ValueError("Each step size must contain exactly eight measured pairs")
        for row in selected:
            prediction = number(row, "implemented_delta_prediction") * 1e5
            actual = number(row, "actual_delta") * 1e5
            if max(abs(prediction), abs(actual)) >= limit:
                raise ValueError("Scatter bounds would clip measured data")
            figure.marker(x + coordinate(prediction), y + coordinate(actual), kind, color, size=3)
    figure.rect(x, y, size, size, fill=None)
    figure.scientific_label(x + size / 2, y - 24, "Stored prediction (×10", panel=panel)
    figure.scientific_label(x - 31, y + size / 2, f"Actual Δ{readout} (×10",
                            anchor="middle", rotation=90, panel=panel)
    # Legend has its own band above the axes; it cannot cover measurements.
    legend_x = x + size / 2 - 46
    for index, (_, color, kind, label) in enumerate(STEP_STYLES):
        marker_x = legend_x + index * 59
        figure.marker(marker_x, y + size + 14, kind, color, size=3)
        if index == 0:
            figure.scientific_label(marker_x + 7, y + size + 11.8, label, exponent="-3",
                                    suffix="", anchor="start", panel=panel)
        else:
            figure.text(marker_x + 7, y + size + 11.8, label, size=6.5, panel=panel, role="legend")
    if panel_caption:
        caption(figure, x + size / 2, y - 44, panel_caption, panel)


def main() -> None:
    sources = load_sources()
    pairs = load_pairs()
    output_rows = load_calibration("calibration.csv")
    feature_rows = load_calibration("sae_bridge/bridge.csv")

    figure = PaperFigure(7.1, 5.75)
    source_signal(figure, sources)
    heatmap(figure, pairs, panel="b", x=327, y=270, field="kappa", scale=1,
            text="(b) Signed effective transfer, κ")
    heatmap(figure, pairs, panel="c", x=65, y=64, field="predicted_delta", scale=1e5,
            text="(c) Ideal SGD prediction (×10")
    scatter(figure, output_rows, panel="d", x=327, y=64, size=136, limit=10,
            ticks=(-10, -5, 0, 5, 10), readout="Y", panel_caption="(d) Output calibration")
    figure.export(OUTPUT / "single_step_transfer")

    bridge = PaperFigure(3.4, 3.2)
    scatter(bridge, feature_rows, panel="sae", x=43, y=39, size=165, limit=7,
            ticks=(-6, -3, 0, 3, 6), readout="F")
    bridge.export(OUTPUT / "sae_bridge_calibration")
    print("Validated: 4 source groups, 16 predictions, 8 pairs x 2 steps per readout; all plotted values finite.")


if __name__ == "__main__":
    main()
