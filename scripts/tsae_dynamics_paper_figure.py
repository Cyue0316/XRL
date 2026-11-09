#!/usr/bin/env python3
"""Restyle the recovered TSAE curves with the paper's shared figure primitives.

Run from any directory: python3 /path/to/XRL/scripts/tsae_dynamics_paper_figure.py
Requires reportlab, pypdfium2, Pillow and Arial (see paper_figure_style.py).
The 696 PDF-recovered values are drawn unchanged; no smoothing or uncertainty
bands are inferred by default. Use --interpolated to draw the separately
generated, rescaled PCHIP version. Outputs go to the paper's figures folder.
"""
import argparse
import json
import math
from pathlib import Path

from reportlab.graphics.shapes import PolyLine
from reportlab.lib.colors import HexColor

from paper_figure_style import BLUE, GRID, RED, TEAL, PaperFigure

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'output/pdf/tsae_recreation/tsae_data.json'
OUTPUT = ROOT / 'papers/beyond-reward-sparsity/figures/tsae_dynamics_combined'
STYLES = ((TEAL, 'o'), (BLUE, 'D'), (RED, 'X'))
FIGURE_WIDTH, FIGURE_HEIGHT = 7.1, 4.66
AXIS_SIZE, TICK_SIZE, CAPTION_SIZE = 8.5, 8, 9.5
TOKEN_SIZE, DESCRIPTION_SIZE, LEGEND_SIZE = 7.2, 7.5, 9
TOKEN_LINES = (
    ("'Hence' / 'Therefore' / 'Thus'",),
    ("'correct' / 'holds' / 'Conclusion'",),
    ("'we'",),
    ("'Therefore'",),
    ("'Therefore', 'so', 'it', 'they'",),
    ("'is'",),
    ("'A', 'B', 'D', 'P'",),
    ("'(', '_{', '_'",),
)
DESCRIPTIONS = (
    'Conclusion connectives', 'Proof verification',
    'First-person derivation voice', 'Conclusion (single-token)',
    'Discourse glue', 'Generic copula filler',
    'Geometry point letters', 'LaTeX subscript brackets',
)


def draw_panel(fig, record, index):
    panel = f'panel-{index}'
    left = 40 + 126 * (index % 4)
    bottom = 212 if index < 4 else 58
    width, height = 84, 80
    fig.register_panel(panel, (left, bottom, width, height))
    xmin, xmax = record['xlim']
    ymin, ymax = record['ylim']
    xp = lambda value: left + (value - xmin) / (xmax - xmin) * width
    yp = lambda value: bottom + (value - ymin) / (ymax - ymin) * height
    exponent = record['exponent']
    ticks = record['yticks']
    scaled_ticks = [value / 10 ** exponent for value in ticks]
    # Keep the original tick locations and precision, including negative values.
    decimals = next(d for d in range(2, 7)
                    if all(math.isclose(value, round(value, d), abs_tol=1e-9)
                           for value in scaled_ticks))
    for value, scaled in zip(ticks, scaled_ticks):
        y = yp(value)
        fig.line(left, y, left + width, y, color=GRID, width=.55)
        fig.line(left - 2.2, y, left, y, width=.5)
        fig.text(left - 4, y - 2.8, f'{scaled:.{decimals}f}'.replace('-', '−'), size=TICK_SIZE,
                 anchor='end', bold=True, panel=panel, role='tick')
    for step in record.get('xticks', (0, 10, 20, 30, 40)):
        x = xp(step)
        fig.line(x, bottom, x, bottom + height, color=GRID, width=.55)
        fig.line(x, bottom - 2.2, x, bottom, width=.5)
        fig.text(x, bottom - 10, str(step), size=TICK_SIZE, bold=True,
                 anchor='middle', panel=panel, role='tick')
    for series, (color, marker) in zip(record['series'], STYLES):
        points = [(xp(step), yp(value)) for step, value in zip(series['steps'], series['values'])]
        # One continuous path avoids rasterization seams between dense segments.
        fig.drawing.add(PolyLine([coordinate for point in points for coordinate in point],
                                strokeColor=HexColor(color), strokeWidth=1.2,
                                fillColor=None, strokeLineJoin=1, strokeLineCap=1))
        marker_points = points
        if 'marker_steps' in series:
            marker_points = [(xp(step), yp(value)) for step, value
                             in zip(series['marker_steps'], series['marker_values'])]
        for x, y in marker_points:
            fig.marker(x, y, marker, color, size=1.35)
    fig.rect(left, bottom, width, height)
    # One shared y label per row leaves room for larger numeric tick labels.
    if index % 4 == 0:
        fig.text(8, bottom + height / 2, 'ReasonScore', size=AXIS_SIZE,
                 rotation=90, anchor='middle', panel=panel)
    fig.scientific_label(left, bottom + height + 4, '×10', exponent=exponent,
                         suffix='', size=7.5, anchor='start', panel=panel)
    fig.text(left + width / 2, bottom + height + 15, TOKEN_LINES[index][0],
             size=TOKEN_SIZE, anchor='middle', panel=panel, role='tokens')
    fig.text(left + width / 2, bottom - 22, record.get('xlabel', 'Training step'), size=AXIS_SIZE,
             anchor='middle', panel=panel)
    fig.text(left + width / 2, bottom - 35,
             f"({'abcdefgh'[index]}) Feature #{record['feature']}",
             size=CAPTION_SIZE, anchor='middle', panel=panel, role='caption')
    fig.text(left + width / 2, bottom - 46, DESCRIPTIONS[index],
             size=DESCRIPTION_SIZE, anchor='middle', panel=panel, role='caption')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interpolated', action='store_true')
    args = parser.parse_args()
    path = DATA.with_name('tsae_data_116_steps.json') if args.interpolated else DATA
    data = json.loads(path.read_text(encoding='utf-8'))
    if len(data['panels']) != 8:
        raise ValueError('Expected eight panels')
    for panel in data['panels']:
        if not args.interpolated and [len(s['values']) for s in panel['series']] != [23, 28, 36]:
            raise ValueError('Unexpected curve lengths')
        for series in panel['series']:
            if len(series['steps']) != len(series['values']):
                raise ValueError('Mismatched x/y arrays')
            if not all(math.isfinite(y) for y in series['values']):
                raise ValueError('Non-finite curve values')
    fig = PaperFigure(FIGURE_WIDTH, FIGURE_HEIGHT)
    
    for i, (label, (color, marker)) in enumerate(zip(('easy', ' frontier', 'hard'), STYLES)):
        x, y = 147 + i * 80, 323
        fig.line(x, y, x + 17, y, color=color, width=1.5)
        fig.marker(x + 8.5, y, marker, color, size=2)
        fig.text(x + 21, y - 3, label, size=LEGEND_SIZE, role='legend')
    for index, panel in enumerate(data['panels']):
        draw_panel(fig, panel, index)
    if args.interpolated:
        resampling = data['resampling']
        ratio = f"{resampling['target_horizon']}/{resampling['source_horizon']}"
    output = OUTPUT.with_name(OUTPUT.name + '_116_steps') if args.interpolated else OUTPUT
    fig.export(output)


if __name__ == '__main__':
    main()
