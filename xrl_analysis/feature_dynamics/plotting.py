"""Paper-style plots of frozen feature statistics on the observed step grid.

Figures deliberately retain every checkpoint, never interpolate missing arms,
and label thresholded descriptive counts as candidates rather than discoveries.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from scripts.paper_figure_style import BLUE, GRID, RED, SPINE, TEAL, PaperFigure
from xrl_analysis.sae.data import digest, within, write_json


def _number(value, name, *, lower=None, upper=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if lower is not None and value < lower or upper is not None and value > upper:
        raise ValueError(f"{name} is outside its allowed range")
    return float(value)


def _step(value):
    if type(value) is not int or value < 0:
        raise ValueError("trainer step must be a nonnegative integer")
    return value


def _label(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise ValueError("arm labels must be nonempty strings of at most 512 characters")
    if any(ord(char) < 32 for char in value):
        raise ValueError("arm labels cannot contain control characters")
    return value.replace("_", "-")


def _style(arm, index):
    lower = arm.lower()
    if "frontier" in lower or "medium" in lower:
        color, marker = BLUE, "D"
    elif "hard" in lower:
        color, marker = RED, "X"
    elif "easy" in lower:
        color, marker = TEAL, "o"
    else:
        color, marker = ((TEAL, "o"), (BLUE, "D"), (RED, "X"))[index % 3]
    return color, marker, (3, 2) if "matched" in lower else None


def _chunks(values, size):
    return [values[i:i + size] for i in range(0, len(values), size)]


def _wrap(text, width, size=6.5):
    from reportlab.pdfbase import pdfmetrics

    # Break very long identifiers too; labels are never silently truncated.
    result, line = [], ""
    for char in text:
        if line and pdfmetrics.stringWidth(line + char, "PaperArial", size) > width:
            result.append(line)
            line = ""
        line += char
    if line:
        result.append(line)
    return result


def _segments(points, max_gap, key):
    segments, current = [], []
    for point in points:
        value = point.get(key)
        if value is None:
            if current:
                segments.append(current)
            current = []
            continue
        if current and max_gap is not None and point["step"] - current[-1]["step"] > max_gap:
            segments.append(current)
            current = []
        current.append(point)
    if current:
        segments.append(current)
    return segments


def _tick(value):
    if abs(value) < 1e-12:
        return "0"
    return f"{value:.3g}"


def _x_ticks(minimum, maximum):
    if minimum == maximum:
        return [minimum]
    if maximum - minimum <= 4:
        return list(range(minimum, maximum + 1))
    return sorted({minimum, maximum, *(round(minimum + (maximum - minimum) * i / 4) for i in (1, 2, 3))})


def _axes(figure, rectangle, panel, *, x_range, y_range, title, ylabel, bounded=False, signed=False):
    x, y, width, height = rectangle
    figure.register_panel(panel, rectangle)
    x0, x1 = x_range
    y0, y1 = y_range
    if x0 == x1:
        x0, x1 = max(0, x0 - .5), x1 + .5
    if signed:
        y0, y1 = -1.0, 1.0
    elif bounded:
        y0, y1 = 0.0, 1.0
    elif y0 == y1:
        span = max(abs(y0) * .1, .05)
        y0, y1 = y0 - span, y1 + span
    else:
        pad = (y1 - y0) * .08
        y0, y1 = y0 - pad, y1 + pad
    if "candidates" in ylabel.lower() or ylabel == "Effective features":
        y0, y1 = 0.0, max(1.0, y1)
    to_x = lambda v: x + (v - x0) / (x1 - x0) * width
    to_y = lambda v: y + (v - y0) / (y1 - y0) * height
    for value in _x_ticks(*x_range):
        pixel = to_x(value)
        figure.line(pixel, y, pixel, y + height, GRID, .55)
        figure.line(pixel, y, pixel, y - 2.2, SPINE, .5)
        figure.text(pixel, y - 11, str(value), size=6, anchor="middle", bold=True, panel=panel)
    for i in range(5):
        value = y0 + (y1 - y0) * i / 4
        pixel = to_y(value)
        figure.line(x, pixel, x + width, pixel, GRID, .55)
        figure.line(x, pixel, x - 2.2, pixel, SPINE, .5)
        figure.text(x - 5, pixel - 2, _tick(value), size=6, anchor="end", bold=True, panel=panel)
    figure.rect(x, y, width, height, fill=None, stroke=SPINE, width=.6)
    figure.text(x + width / 2, y - 25, "Trainer step", anchor="middle", panel=panel)
    figure.text(x - 37, y + height / 2, ylabel, anchor="middle", rotation=90, panel=panel)
    figure.text(x + width / 2, y + height + 10, title, size=7.2, anchor="middle", bold=True, panel=panel)
    return to_x, to_y


def _legend_lines(entries, width):
    return [(label, style, _wrap(label, width - 29)) for label, style in entries]


def _legend(figure, entries, top):
    cursor = top
    for _, (color, marker, dash), lines in entries:
        figure.line(45, cursor + 2, 61, cursor + 2, color, 1.5, dash=dash)
        figure.marker(53, cursor + 2, marker, color, size=2)
        for index, line in enumerate(lines):
            figure.text(69, cursor - index * 9, line)
        cursor -= len(lines) * 9 + 4


def _curve(figure, points, key, mapper, style, max_gap):
    to_x, to_y = mapper
    color, marker, dash = style
    segments = _segments(points, max_gap, key)
    for segment in segments:
        for first, second in zip(segment, segment[1:]):
            figure.line(to_x(first["step"]), to_y(first[key]), to_x(second["step"]), to_y(second[key]),
                        color, 1.5, dash=dash)
        # Sparse markers do not downsample the line; isolated points stay visible.
        for index, point in enumerate(segment):
            if point.get("infer", False):
                figure.marker(to_x(point["step"]), to_y(point[key]), "^", color, size=2.5)
            elif len(points) <= 24 or len(segment) == 1 or index in (0, len(segment) - 1):
                figure.marker(to_x(point["step"]), to_y(point[key]), marker, color, size=2)
    return [[point["step"] for point in segment] for segment in segments]


def _export(figure, output, name, metadata):
    stem = within(output, name)
    layout = figure.check_layout()
    figure.export(stem)
    return {"name": name, "paths": {suffix: str(stem.with_suffix("." + suffix)) for suffix in ("pdf", "svg", "png")},
            "layout": layout, **metadata}


def _comparison_pages(report, output):
    grouped = defaultdict(lambda: defaultdict(list))
    seen = set()
    for comparison in report.get("comparisons", []):
        kind, arm, seed = comparison["kind"], comparison["arm"], comparison["seed"]
        if kind not in ("base", "matched"):
            raise ValueError("comparison kind must be base or matched")
        _label(arm)
        _label(str(comparison["reference_arm"]))
        step = _step(comparison["step"])
        if type(seed) is not int or type(comparison.get("infer", False)) is not bool:
            raise ValueError("seed must be an integer and infer a boolean")
        # Two contrasts may share a left arm (e.g. hard_only vs matched and vs easy_only);
        # each (arm, reference) pair is its own curve, matching the grouping below.
        identity = kind, arm, comparison["reference_arm"], seed, step
        if identity in seen:
            raise ValueError("duplicate comparison at one trainer step")
        seen.add(identity)
        cells = [cell for cell in comparison["cells"] if cell["stratum"] == "all"]
        if len(cells) != 1:
            raise ValueError("each comparison needs exactly one all-question cell")
        cell = cells[0]
        point = {"step": step, "infer": cell.get("infer", comparison.get("infer", False))}
        for key in ("reinforced", "suppressed", "top_k_mass", "effective_features"):
            value = cell.get("descriptive_" + key, cell[key]) if key in ("reinforced", "suppressed") else cell[key]
            point[key] = None if value is None and key in ("top_k_mass", "effective_features") else _number(
                value, key, lower=0, upper=1 if key == "top_k_mass" else None)
        grouped[kind, seed][arm, comparison["reference_arm"]].append(point)
    pages = []
    for (kind, seed), arms in sorted(grouped.items()):
        for batch_index, batch in enumerate(_chunks(sorted(arms), 3), 1):
            # Instantiate before measuring text so that exact Arial metrics exist.
            PaperFigure(7.1, 4.5)
            entries = _legend_lines([(_label(arm) + " vs " + _label(reference), _style(arm, i))
                                     for i, (arm, reference) in enumerate(batch)], 455)
            legend_height = sum(len(lines) * 9 + 4 for _, _, lines in entries)
            height = 407 + legend_height
            figure = PaperFigure(7.1, height / 72)
            figure.text(255.6, height - 18, f"Feature changes relative to {kind} | seed {seed}",
                        size=8, bold=True, anchor="middle")
            _legend(figure, entries, height - 35)
            max_gap = report.get("max_step_gap")
            all_points = [point for key in batch for point in arms[key]]
            x_range = min(p["step"] for p in all_points), max(p["step"] for p in all_points)
            metrics = (("reinforced", "Reinforced candidates"), ("suppressed", "Suppressed candidates"),
                       ("top_k_mass", "Top-k change mass"), ("effective_features", "Effective features"))
            trace = []
            for index, (key, label) in enumerate(metrics):
                left, bottom = 53 + (index % 2) * 249, 225 - (index // 2) * 178
                values = [p[key] for p in all_points if p[key] is not None]
                mapper = _axes(figure, (left, bottom, 190, 128), str(index), x_range=x_range,
                               y_range=(min(values), max(values)) if values else (0., 1.), title=f"({chr(97 + index)}) {label}",
                               ylabel=label, bounded=key == "top_k_mass")
                if not values:
                    figure.text(left + 95, bottom + 64, "Undefined (zero change mass)",
                                size=6.5, anchor="middle", panel=str(index))
                for arm_index, identity in enumerate(batch):
                    points = sorted(arms[identity], key=lambda p: p["step"])
                    segments = _curve(figure, points, key, mapper, _style(identity[0], arm_index), max_gap)
                    trace.append({"arm": identity[0], "reference_arm": identity[1], "metric": key,
                                  "steps": [p["step"] for p in points], "segments": segments,
                                  "values": [p[key] for p in points],
                                  "inference_steps": [p["step"] for p in points if p["infer"]]})
            figure.text(255.6, 7, "All questions; triangles mark inference checkpoints; counts are descriptive candidates.",
                        size=6, anchor="middle")
            name = f"changes-{kind}-seed-{seed}-page-{batch_index:02d}"
            pages.append(_export(figure, output, name, {"kind": kind, "seed": seed, "series": trace}))
    return pages


def _trajectory_pages(report, output):
    grouped = defaultdict(dict)
    for trajectory in report.get("trajectories", []):
        feature, arm, seed = trajectory["feature_id"], trajectory["arm"], trajectory["seed"]
        if type(feature) is not int or feature < 0 or type(seed) is not int:
            raise ValueError("feature IDs and seeds must be integers")
        _label(arm)
        identity = feature, arm
        if identity in grouped[seed]:
            raise ValueError("duplicate feature trajectory")
        points, seen = [], set()
        for point in trajectory["points"]:
            step = _step(point["step"])
            if step in seen:
                raise ValueError("duplicate step in feature trajectory")
            seen.add(step)
            points.append({"step": step, "amplitude": _number(point["amplitude"], "amplitude"),
                           "mean_activation": _number(point["mean_activation"], "mean_activation", lower=0),
                           "firing_rate": _number(point["firing_rate"], "firing_rate", lower=0, upper=1)})
        if not points:
            raise ValueError("feature trajectories cannot be empty")
        grouped[seed][identity] = sorted(points, key=lambda p: p["step"])
    pages = []
    for seed, trajectories in sorted(grouped.items()):
        features = sorted({feature for feature, _ in trajectories})
        arms = sorted({arm for _, arm in trajectories})
        for arms_index, arm_batch in enumerate(_chunks(arms, 6), 1):
            for feature_index, feature_batch in enumerate(_chunks(features, 2), 1):
                included = {(feature, arm): trajectories[feature, arm] for feature in feature_batch
                            for arm in arm_batch if (feature, arm) in trajectories}
                if not included:
                    continue
                visible_features = [feature for feature in feature_batch if any(f == feature for f, _ in included)]
                visible_arms = [arm for arm in arm_batch if any(a == arm for _, a in included)]
                PaperFigure(7.1, 4.5)
                entries = _legend_lines([(_label(arm), _style(arm, i)) for i, arm in enumerate(visible_arms)], 455)
                legend_height = sum(len(lines) * 9 + 4 for _, _, lines in entries)
                height = 59 + legend_height + len(visible_features) * 181
                figure = PaperFigure(7.1, height / 72)
                figure.text(255.6, height - 18, f"Frozen feature trajectories | seed {seed}",
                            size=8, bold=True, anchor="middle")
                _legend(figure, entries, height - 35)
                trace = []
                for row, feature in enumerate(visible_features):
                    all_points = [p for (f, _), points in included.items() if f == feature for p in points]
                    x_range = min(p["step"] for p in all_points), max(p["step"] for p in all_points)
                    for column, (key, label) in enumerate((("amplitude", "Decoder-weighted activation"),
                                                         ("firing_rate", "Firing rate"))):
                        bottom = 47 + 181 * (len(visible_features) - row - 1)
                        values = [p[key] for p in all_points]
                        panel = f"feature-{feature}-{key}"
                        mapper = _axes(figure, (53 + column * 249, bottom, 190, 125), panel,
                                       x_range=x_range, y_range=(min(values), max(values)),
                                       title=f"Feature {feature}: {label if column else 'amplitude'}", ylabel=label,
                                       bounded=key == "firing_rate")
                        for arm_index, arm in enumerate(visible_arms):
                            if (feature, arm) not in included:
                                continue
                            points = included[feature, arm]
                            segments = _curve(figure, points, key, mapper, _style(arm, arm_index), report.get("max_step_gap"))
                            trace.append({"feature_id": feature, "arm": arm, "metric": key,
                                          "steps": [p["step"] for p in points], "segments": segments})
                figure.text(255.6, 7, "Observed checkpoints only; dashed lines denote matched training arms.",
                            size=6, anchor="middle")
                name = f"trajectories-seed-{seed}-arms-{arms_index:02d}-page-{feature_index:02d}"
                pages.append(_export(figure, output, name, {"kind": "trajectories", "seed": seed, "series": trace}))
    return pages


def _similarity_pages(report, output):
    grouped = defaultdict(lambda: defaultdict(list))
    metrics = (("cosine", "Signed change cosine"), ("sign_agreement", "Shared-feature sign agreement"),
               ("reinforced_jaccard", "Reinforced-set Jaccard"), ("suppressed_jaccard", "Suppressed-set Jaccard"))
    for row in report.get("similarities", []):
        if row["stratum"] != "all":
            continue
        key = row["basis"], row["kind"], row["left_seed"], row["right_seed"]
        if key[0] not in ("base", "matched") or key[1] not in ("cross_arm", "cross_seed"):
            raise ValueError("invalid similarity basis/kind")
        if any(type(seed) is not int for seed in key[2:]):
            raise ValueError("similarity seeds must be integers")
        pair = tuple(row[k] for k in ("left_arm", "left_reference", "right_arm", "right_reference"))
        for name in pair:
            _label(name)
        point = {"step": _step(row["step"])}
        for name, _ in metrics:
            value = row[name] if name in ("cosine", "sign_agreement") else row[name.removesuffix("_jaccard")]["jaccard"]
            point[name] = None if value is None else _number(value, name, lower=-1 if name == "cosine" else 0, upper=1)
        if any(p["step"] == point["step"] for p in grouped[key][pair]):
            raise ValueError("duplicate similarity at one trainer step")
        grouped[key][pair].append(point)
    pages = []
    for group_index, (group, pairs) in enumerate(sorted(grouped.items()), 1):
        basis, kind, seed_a, seed_b = group
        for batch_index, batch in enumerate(_chunks(sorted(pairs), 3), 1):
            styles = [(TEAL, "o", None), (BLUE, "D", None), (RED, "X", None)]
            labels = [f"{_label(a)} vs {_label(b)}" if basis == "base" else
                      f"({_label(a)} - {_label(ra)}) vs ({_label(b)} - {_label(rb)})" for a, ra, b, rb in batch]
            PaperFigure(7.1, 4.5)
            entries = _legend_lines(list(zip(labels, styles)), 455)
            legend_height = sum(len(lines) * 9 + 4 for _, _, lines in entries)
            height = 407 + legend_height
            figure = PaperFigure(7.1, height / 72)
            figure.text(255.6, height - 18, f"Feature similarity | {basis} | seeds {seed_a}/{seed_b}",
                        size=8, bold=True, anchor="middle")
            _legend(figure, entries, height - 35)
            points = [p for pair in batch for p in pairs[pair]]
            trace = []
            for index, (metric, label) in enumerate(metrics):
                left, bottom = 53 + (index % 2) * 249, 225 - (index // 2) * 178
                mapper = _axes(figure, (left, bottom, 190, 128), str(index),
                               x_range=(min(p["step"] for p in points), max(p["step"] for p in points)),
                               y_range=(-1, 1) if metric == "cosine" else (0, 1),
                               title=f"({chr(97 + index)}) {label}", ylabel=label, bounded=metric != "cosine", signed=metric == "cosine")
                if all(p[metric] is None for p in points):
                    figure.text(left + 95, bottom + 64, "Undefined (no comparable changes)", size=6, anchor="middle", panel=str(index))
                for pair_index, pair in enumerate(batch):
                    ordered = sorted(pairs[pair], key=lambda p: p["step"])
                    segments = _curve(figure, ordered, metric, mapper, styles[pair_index], report.get("max_step_gap"))
                    trace.append({"pair": list(pair), "metric": metric, "steps": [p["step"] for p in ordered],
                                  "values": [p[metric] for p in ordered], "segments": segments})
            figure.text(255.6, 7, "All questions; descriptive candidates; exact shared steps; undefined values remain blank.",
                        size=6, anchor="middle")
            pages.append(_export(figure, output, f"similarity-{group_index:02d}-page-{batch_index:02d}",
                                 {"kind": "similarity", "basis": basis, "comparison_kind": kind,
                                  "seeds": [seed_a, seed_b], "series": trace}))
    return pages


def _similarity_matrix_pages(report, output):
    """One exact endpoint per basis/seed; never fill a missing pair from another step."""
    groups = defaultdict(list)
    for row in report.get("similarities", []):
        if row["stratum"] == "all" and row["kind"] == "cross_arm":
            groups[row["basis"], row["left_seed"]].append(row)
    metrics = (("cosine", "Signed change cosine"), ("sign_agreement", "Sign agreement"),
               ("reinforced", "Reinforced-set Jaccard"), ("suppressed", "Suppressed-set Jaccard"))
    pages = []
    for group_index, ((basis, seed), rows) in enumerate(sorted(groups.items()), 1):
        step = max(row["step"] for row in rows)
        arms = sorted({(r[side + "_arm"], r[side + "_reference"]) for r in rows for side in ("left", "right")})
        labels = {arm: f"A{i + 1}" for i, arm in enumerate(arms)}
        lookup = {}
        for row in rows:
            if row["step"] == step:
                left, right = (row["left_arm"], row["left_reference"]), (row["right_arm"], row["right_reference"])
                lookup[left, right] = lookup[right, left] = row
        for row_index, row_arms in enumerate(_chunks(arms, 6), 1):
            for col_index, col_arms in enumerate(_chunks(arms, 6), 1):
                shown = sorted(set(row_arms + col_arms))
                PaperFigure(7.1, 4.5)
                entries = _legend_lines([(f"{labels[a]}: {_label(a[0])}" +
                                          (f" - {_label(a[1])}" if basis == "matched" else ""), (SPINE, "o", None))
                                         for a in shown], 455)
                height = 445 + sum(len(lines) * 9 + 4 for _, _, lines in entries)
                figure = PaperFigure(7.1, height / 72)
                figure.text(255.6, height - 18, f"Feature similarity matrix | {basis} | seed {seed} | step {step}",
                            size=8, bold=True, anchor="middle")
                _legend(figure, entries, height - 35)
                matrices = []
                for index, (metric, title) in enumerate(metrics):
                    left, bottom = 60 + (index % 2) * 249, 247 - (index // 2) * 198
                    width, height_grid = 174, 145
                    cell_w, cell_h = width / len(col_arms), height_grid / len(row_arms)
                    panel = str(index)
                    figure.register_panel(panel, (left, bottom, width, height_grid))
                    figure.text(left + width / 2, bottom - 29, title, size=7, bold=True, anchor="middle")
                    for j, arm in enumerate(col_arms):
                        figure.text(left + (j + .5) * cell_w, bottom - 12, labels[arm], size=6.5, anchor="middle")
                    values = []
                    for i, arm_a in enumerate(row_arms):
                        y = bottom + (len(row_arms) - i - .5) * cell_h
                        figure.text(left - 7, y - 2, labels[arm_a], size=6.5, anchor="end")
                        row_values = []
                        for j, arm_b in enumerate(col_arms):
                            record = lookup.get((arm_a, arm_b))
                            value = None if record is None else (record[metric]["jaccard"] if metric in ("reinforced", "suppressed") else record[metric])
                            fill = "#EEEEEE"
                            if value is not None:
                                value = _number(value, metric, lower=-1 if metric == "cosine" else 0, upper=1)
                                color = RED if value < 0 else BLUE
                                rgb = [int(color[k:k + 2], 16) for k in (1, 3, 5)]
                                fill = "#" + "".join(f"{round(255 + (v - 255) * abs(value) * .6):02x}" for v in rgb)
                            x = left + j * cell_w
                            figure.rect(x, y - cell_h / 2, cell_w, cell_h, fill=fill, stroke="#FFFFFF")
                            figure.text(x + cell_w / 2, y - 2, "--" if value is None else f"{value:.2f}",
                                        size=6.5, anchor="middle", panel=panel)
                            row_values.append(value)
                        values.append(row_values)
                    matrices.append({"metric": metric, "values": values})
                figure.text(255.6, 7, "All questions; gray --: self, missing pair, or undefined; no values borrowed from earlier steps.",
                            size=6, anchor="middle")
                pages.append(_export(figure, output, f"similarity-matrix-{group_index:02d}-{row_index:02d}-{col_index:02d}",
                                     {"kind": "similarity_matrix", "basis": basis, "seed": seed, "step": step,
                                      "row_arms": row_arms, "column_arms": col_arms, "matrices": matrices}))
    return pages


def render_report(report_path, output_dir):
    """Render a summary into a new directory; reject overwrites and unsafe paths.

    Returns a layout manifest with original step lists, segment boundaries and
    output paths. Feature selection belongs upstream: only supplied trajectories
    are plotted, including when a report happens to be a confirmation report.
    """
    def invalid(value):
        raise ValueError(f"non-finite JSON number: {value}")

    report_path = Path(report_path).resolve(strict=True)
    report = json.loads(report_path.read_text(encoding="utf-8"), parse_constant=invalid)
    if report.get("schema_version") != 1 or not isinstance(report.get("plan_id"), str):
        raise ValueError("plotting requires a version-1 report with plan_id")
    if report.get("max_step_gap") is not None:
        _number(report["max_step_gap"], "max_step_gap", lower=1)
    if not report.get("comparisons") and not report.get("trajectories") and not report.get("similarities"):
        raise ValueError("report has no comparisons or frozen feature trajectories")
    output = Path(output_dir).expanduser()
    # COSEC: a fresh root prevents exports from following pre-existing child
    # symlinks or overwriting a prior analysis; generated filenames are fixed.
    if output.is_symlink() or output.exists():
        raise FileExistsError(f"plot output must be a new directory: {output}")
    output = output.resolve()
    if report_path.is_relative_to(output):
        raise ValueError("plot output cannot contain the input report")
    output.mkdir(parents=True, exist_ok=False)
    pages = (_comparison_pages(report, output) + _trajectory_pages(report, output)
             + _similarity_pages(report, output) + _similarity_matrix_pages(report, output))
    result = {"schema_version": 1, "plan_id": report["plan_id"], "source_sha256": digest(report_path),
              "style_reference": "papers/beyond-reward-sparsity/figures/difficulty_signal_dynamics.pdf",
              "max_step_gap": report.get("max_step_gap"), "smoothing": False,
              "checkpoint_downsampling": False, "pages": pages}
    manifest = within(output, "layout.json")
    write_json(manifest, result)
    return {**result, "manifest": str(manifest)}
