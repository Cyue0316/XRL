#!/usr/bin/env python3
"""Alternative main-text screening figure from the archived exact sign counts.

Uses the paper's vector style. Sign proportions refer to questions; mixed-reward
rates refer to rollout groups. No question-level score distribution is invented.
"""
import json
from pathlib import Path

from paper_figure_style import BLUE, GRID, INK, RED, PaperFigure

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'analysis_artifacts/chapter5_attribution_screening/provenance.json'
OUTPUT = ROOT / 'papers/beyond-reward-sparsity/figures/feature_source_direction'
ZERO = '#B8BDC5'


def main():
    data = json.loads(SOURCE.read_text(encoding='utf-8'))
    records = data['records']
    if len(records) != 2 or sum(r['n'] for r in records) != 429:
        raise ValueError('Expected two strata totaling 429 questions')
    fig = PaperFigure(7.1, 2.1)
    left, width = 99, 222
    right, right_width = 388, 100
    fig.register_panel('sign', (left, 57, width, 56))
    fig.register_panel('availability', (right, 57, right_width, 56))
    fig.text(8, 135, 'Source stratum', size=8.5, bold=True)
    for x, label, color in ((110, 'Negative', BLUE), (195, 'Positive', RED), (276, 'Zero', ZERO)):
        fig.rect(x, 134, 7, 7, fill=color, stroke=None)
        fig.text(x + 11, 135, label, size=8.5, panel='sign', role='legend')
    for value in (0, 25, 50, 75, 100):
        x = left + width * value / 100
        fig.line(x, 57, x, 113, color=GRID, width=.45)
        fig.text(x, 43, str(value), size=8, bold=True, anchor='middle', panel='sign')
    for value in (0, 50, 100):
        x = right + right_width * value / 100
        fig.line(x, 57, x, 113, color=GRID, width=.45)
        fig.text(x, 43, str(value), size=8, bold=True, anchor='middle', panel='availability')
    for record, y in zip(records, (103, 67)):
        positive, negative, zero = record['signs']
        n = record['n']
        if sum(record['signs']) != n or not 0 <= record['mixed'] <= 1:
            raise ValueError('Invalid archived counts or group rate')
        fig.text(8, y + 1, record['name'].capitalize(), size=8.5, bold=True)
        fig.text(8, y - 11, f'n = {n} questions', size=7.5)
        start = left
        for count, color in ((negative, BLUE), (positive, RED), (zero, ZERO)):
            if not count:
                continue
            share = count / n
            span = width * share
            fig.rect(start, y - 10, span, 20, fill=color, stroke='#FFFFFF', width=.5)
            if color != ZERO:
                fig.text(start + span / 2, y - 3, f'{share:.1%} ({count})',
                         size=8.5, anchor='middle', color='#FFFFFF', panel='sign')
            else:
                fig.line(start + span, y, start + span + 5, y, color=ZERO, width=.7)
                fig.text(start + span + 8, y - 2.5, f'{share:.1%} ({count})',
                         size=7.5, panel='sign')
            start += span
        rate = record['mixed']
        fig.line(right, y, right + right_width, y, color=GRID, width=2)
        x = right + right_width * rate
        fig.marker(x, y, 'o', INK, size=2.8)
        fig.text(x, y + 8, f'{100 * rate:.1f}%', size=9,
                 anchor='middle', bold=True, panel='availability')
    fig.text(left + width / 2, 28, 'Questions (%)', size=9, anchor='middle', panel='sign')
    fig.text(right + right_width / 2, 28, 'Rollout groups (%)', size=9,
             anchor='middle', panel='availability')
    fig.text(left + width / 2, 8, '(a) Predicted influence sign', size=10,
             anchor='middle', panel='sign')
    fig.text(right + right_width / 2, 8, '(b) Signal availability', size=10,
             anchor='middle', panel='availability')
    fig.export(OUTPUT)


if __name__ == '__main__':
    main()
