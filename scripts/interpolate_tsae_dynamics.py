#!/usr/bin/env python3
"""Rescale all source steps by 116/58 and interpolate with SciPy PCHIP.

Run: python3 scripts/interpolate_tsae_dynamics.py
Then: python3 scripts/tsae_dynamics_paper_figure.py --interpolated

Writes a 116-step CSV grid (blank outside each curve's support) and JSON with
dense plotting coordinates and original source markers. Does not extrapolate,
smooth away original observations, or change the source JSON.
"""
import copy
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'output/pdf/tsae_recreation'
SOURCE = DIRECTORY / 'tsae_data.json'
TARGET = 116
SOURCE_HORIZON = 58


def main():
    source = json.loads(SOURCE.read_text(encoding='utf-8'))
    data = copy.deepcopy(source)
    original_max = max(max(s['steps']) for p in source['panels'] for s in p['series'])
    if original_max != 46:
        raise ValueError('Expected original shared maximum step 46')
    # Use the user-specified training horizon, not the longest observed curve.
    factor = TARGET / SOURCE_HORIZON
    grid = np.arange(1, TARGET + 1, dtype=float)
    rows = []
    summary = []
    data['resampling'] = {
        'method': 'PCHIP', 'scale': factor,
        'source_horizon': SOURCE_HORIZON, 'target_horizon': TARGET,
        'mapping': 'rescaled_step = original_step * 116 / 58',
        'grid': list(range(1, TARGET + 1)), 'extrapolation': False,
        'meaning': 'Visualization interpolation of recovered PDF data, not new training observations.',
    }
    for panel in data['panels']:
        panel['xlim'] = [-3, 120]
        panel['xticks'] = [0, 32, 64, 96, 116]
        panel['xlabel'] = 'Rescaled training step'
        for series in panel['series']:
            x = np.asarray(series['steps'], dtype=float) * factor
            y = np.asarray(series['values'], dtype=float)
            if not np.all(np.isfinite(y)) or not np.all(np.diff(x) > 0):
                raise ValueError('Expected finite values and strictly increasing steps')
            interpolator = PchipInterpolator(x, y, extrapolate=False)
            grid_y = interpolator(grid)
            for step, value in zip(grid, grid_y):
                rows.append((panel['feature'], series['label'], int(step),
                             '' if np.isnan(value) else float(value),
                             'outside_source_range' if np.isnan(value) else 'interpolated'))
            # Dense coordinates preserve curvature in the exported vector file;
            # the exact 116-step analysis grid is stored separately in the CSV.
            dense_x = np.unique(np.concatenate((np.linspace(x[0], x[-1], 700), x,
                                                grid[(grid >= x[0]) & (grid <= x[-1])])))
            dense_y = interpolator(dense_x)
            if not np.all(np.isfinite(dense_y)):
                raise ValueError('Interpolation produced non-finite plotting values')
            if not np.allclose(interpolator(x), y, rtol=1e-12, atol=1e-15):
                raise ValueError('Source nodes changed')
            # A shape-preserving interpolator must remain within each interval's
            # endpoint values, including the negative-valued panels.
            for i in range(len(x) - 1):
                values = dense_y[(dense_x >= x[i]) & (dense_x <= x[i + 1])]
                if values.min() < min(y[i:i+2]) - 1e-15 or values.max() > max(y[i:i+2]) + 1e-15:
                    raise ValueError('Unexpected interpolation overshoot')
            series['marker_steps'], series['marker_values'] = x.tolist(), y.tolist()
            series['steps'], series['values'] = dense_x.tolist(), dense_y.tolist()
            summary.append(dict(feature=panel['feature'], split=series['label'],
                                start=float(x[0]), end=float(x[-1]),
                                grid_points=int(np.isfinite(grid_y).sum())))
    (DIRECTORY / 'tsae_data_116_steps.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    with (DIRECTORY / 'tsae_data_116_steps.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('feature', 'split', 'rescaled_training_step', 'reason_score', 'status'))
        writer.writerows(rows)
    (DIRECTORY / 'tsae_interpolation_check.json').write_text(json.dumps({
        'source_nodes_preserved': True, 'interval_overshoot': False,
        'extrapolation': False, 'grid_rows': len(rows), 'curves': summary,
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Validated {len(summary)} curves; exported {len(rows)} grid rows (including blank out-of-range cells).')
    for record in summary[:3]:
        print(record)


if __name__ == '__main__':
    main()
