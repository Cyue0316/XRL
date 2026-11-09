"""Exercise arbitrary checkpoint grids and paper-style layout contracts."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("reportlab")
pytest.importorskip("pypdfium2")

from xrl_analysis.feature_dynamics.plotting import _curve, render_report

STEPS = [0, 1, 2, 3, 7, 11, 116]
ARMS = ["easy_only", "frontier_only", "hard_only", "natural_size_matched_easy",
        "natural_size_matched_frontier", "natural_size_matched_hard"]


def synthetic_report():
    comparisons = []
    for index, arm in enumerate(ARMS):
        for step in STEPS:
            comparisons.append({
                "id": f"{arm}-{step}", "kind": "base", "arm": arm, "reference_arm": "base", "seed": 42,
                "step": step, "infer": step in (11, 116), "cells": [{"stratum": "all", "questions": 12,
                    "reinforced": step + index, "suppressed": step / 2 + index, "unresolved": 200,
                    "top_k_mass": .2 + step / 400, "effective_features": 10 + step / 5}]})
    for comparison in list(comparisons):
        if comparison["arm"] in ARMS[:3]:
            new = copy.deepcopy(comparison)
            new.update(id="matched-" + new["id"], kind="matched",
                       reference_arm=ARMS[3 + ARMS.index(new["arm"])])
            comparisons.append(new)
    trajectories = [{"feature_id": feature, "arm": arm, "seed": 42,
                     "points": [{"step": step, "amplitude": .1 + step / 100 + index / 20,
                                 "mean_activation": .02 + step / 500, "firing_rate": .05 + step / 200}
                                for step in STEPS]}
                    for feature in (17, 1614) for index, arm in enumerate(ARMS)]
    return {"schema_version": 1, "plan_id": "frozen-unit-test", "max_step_gap": 10,
            "comparisons": comparisons, "trajectories": trajectories, "coverage": {}}


def write_report(tmp_path, report):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(report))
    return path


def test_full_report_real_step_grid_six_arms_and_layout(tmp_path):
    report = synthetic_report()
    result = render_report(write_report(tmp_path, report), tmp_path / "plots")
    assert len(result["pages"]) == 4
    assert result["checkpoint_downsampling"] is False
    assert result["smoothing"] is False
    for page in result["pages"]:
        assert page["layout"]["overlaps"] == 0
        for path in page["paths"].values():
            assert Path(path).stat().st_size > 100
        for trace in page["series"]:
            assert trace["steps"] == STEPS
            assert trace["segments"] == [STEPS[:-1], [116]]
            if "inference_steps" in trace:
                assert trace["inference_steps"] == [11, 116]
    assert {p["kind"] for p in result["pages"]} == {"base", "matched", "trajectories"}
    stored = json.loads(Path(result["manifest"]).read_text())
    assert stored["plan_id"] == report["plan_id"]
    assert stored["max_step_gap"] == 10
    svg = Path(result["pages"][0]["paths"]["svg"]).read_text()
    assert "Reinforced candidates" in svg
    assert "significant" not in svg.lower()


def test_long_labels_and_multiple_seeds_are_paginated(tmp_path, monkeypatch):
    report = synthetic_report()
    report["comparisons"] = []
    long_label = "hard_only_" + "long_diagnostic_arm_identifier_" * 6
    report["trajectories"] = [t for t in report["trajectories"] if t["feature_id"] == 17]
    report["trajectories"][0]["arm"] = long_label
    more = copy.deepcopy(report["trajectories"])
    for trajectory in more:
        trajectory["seed"] = 43
    report["trajectories"].extend(more)
    # Layout remains real; this case need not spend time rendering PNG twice.
    from scripts.paper_figure_style import PaperFigure
    monkeypatch.setattr(PaperFigure, "export", lambda self, path: self.check_layout())
    result = render_report(write_report(tmp_path, report), tmp_path / "plots")
    assert [page["seed"] for page in result["pages"]] == [42, 43]
    assert all(page["layout"]["overlaps"] == 0 for page in result["pages"])
    assert all(any(trace["arm"] == long_label for trace in page["series"]) for page in result["pages"])


def test_dense_curve_keeps_all_checkpoints_without_dense_markers():
    class Recorder:
        def __init__(self):
            self.lines, self.markers = [], []

        def line(self, *args, **kwargs):
            self.lines.append(args)

        def marker(self, *args, **kwargs):
            self.markers.append(args)

    recorder = Recorder()
    points = [{"step": step, "value": step / 116} for step in range(117)]
    segments = _curve(recorder, points, "value", (lambda x: x, lambda y: y), ("#3B82F6", "D", None), 10)
    assert segments == [list(range(117))]
    assert len(recorder.lines) == 116
    assert [p[0] for p in recorder.markers] == [0, 116]


def test_zero_mass_is_undefined_and_inference_counts_do_not_change_curve(tmp_path, monkeypatch):
    from scripts.paper_figure_style import PaperFigure
    monkeypatch.setattr(PaperFigure, "export", lambda self, path: self.check_layout())
    report = synthetic_report()
    report["trajectories"] = []
    report["comparisons"] = [c for c in report["comparisons"] if c["arm"] == "easy_only" and c["kind"] == "base"]
    for comparison in report["comparisons"]:
        comparison["cells"][0].update(descriptive_reinforced=42, descriptive_suppressed=7,
                                     reinforced=0, suppressed=0, top_k_mass=None,
                                     effective_features=None, infer=False)
    result = render_report(write_report(tmp_path, report), tmp_path / "plots")
    series = result["pages"][0]["series"]
    assert next(s for s in series if s["metric"] == "reinforced")["values"] == [42] * len(STEPS)
    assert next(s for s in series if s["metric"] == "suppressed")["values"] == [7] * len(STEPS)
    assert all(s["inference_steps"] == [] for s in series)
    assert next(s for s in series if s["metric"] == "top_k_mass")["segments"] == []


@pytest.mark.parametrize("mutation,error", [
    (lambda r: r["trajectories"][0]["points"].append(r["trajectories"][0]["points"][0]), "duplicate step"),
    (lambda r: r["comparisons"].append(r["comparisons"][0]), "duplicate comparison"),
    (lambda r: r["comparisons"][0]["cells"].append(r["comparisons"][0]["cells"][0]), "exactly one"),
    (lambda r: r["trajectories"][0]["points"][0].update(firing_rate=1.1), "allowed range"),
    (lambda r: r.update(max_step_gap=0), "allowed range"),
    (lambda r: r["comparisons"][0]["cells"][0].update(reinforced=float("nan")), "non-finite"),
])
def test_reject_invalid_report(tmp_path, monkeypatch, mutation, error):
    from scripts.paper_figure_style import PaperFigure
    monkeypatch.setattr(PaperFigure, "export", lambda self, path: self.check_layout())
    report = synthetic_report()
    mutation(report)
    with pytest.raises(ValueError, match=error):
        render_report(write_report(tmp_path, report), tmp_path / "plots")


def test_refuses_existing_output_and_symlink(tmp_path):
    report = write_report(tmp_path, synthetic_report())
    existing = tmp_path / "plots"
    existing.mkdir()
    (existing / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError, match="new directory"):
        render_report(report, existing)
    assert (existing / "keep.txt").read_text() == "keep"
    (tmp_path / "link").symlink_to(existing, target_is_directory=True)
    with pytest.raises(FileExistsError, match="new directory"):
        render_report(report, tmp_path / "link")


def test_similarity_curves_and_matrix_retain_gaps_and_undefined_cells(tmp_path):
    from xrl_analysis.feature_dynamics.similarity import compare_changes

    rows = []
    for right_arm, steps in (("hard_only", [1, 3, 116]), ("frontier_only", [1, 3])):
        for step in steps:
            a = {"mean_delta": [1, -1], "descriptive_classification": [1, -1]}
            b = {"mean_delta": [-1, 1], "descriptive_classification": [-1, 1]}
            if step == 3:
                a = b = {"mean_delta": [0, 0], "descriptive_classification": [0, 0]}
            rows.append({"basis": "base", "kind": "cross_arm", "left_seed": 42, "right_seed": 42,
                         "left_arm": "easy_only", "right_arm": right_arm, "left_reference": "base",
                         "right_reference": "base", "step": step, "stratum": "all",
                         **compare_changes(a, b, top_ks=[1])})
    report = {"schema_version": 1, "plan_id": "similarity-synthetic", "max_step_gap": 10, "similarities": rows}
    result = render_report(write_report(tmp_path, report), tmp_path / "plots")
    assert [p["kind"] for p in result["pages"]] == ["similarity", "similarity_matrix"]
    for page in result["pages"]:
        assert page["layout"]["overlaps"] == 0
        assert all(Path(p).stat().st_size > 100 for p in page["paths"].values())
    curves, matrix = result["pages"]
    trace = next(t for t in curves["series"] if t["pair"][2] == "hard_only" and t["metric"] == "cosine")
    assert trace["steps"] == [1, 3, 116]
    assert trace["segments"] == [[1], [116]]
    assert trace["values"][1] is None
    assert trace["values"][0] == trace["values"][2] == pytest.approx(-1)
    assert matrix["step"] == 116
    values = next(m["values"] for m in matrix["matrices"] if m["metric"] == "cosine")
    assert values[0][2] == pytest.approx(-1)
    assert values[0][1] is None  # no frontier measurement at 116; do not borrow step3
    assert all(values[i][i] is None for i in range(3))


def test_similarity_plot_rejects_duplicate_pairs(tmp_path):
    row = {"basis": "base", "kind": "cross_arm", "left_seed": 42, "right_seed": 42,
           "left_arm": "easy", "right_arm": "hard", "left_reference": "base", "right_reference": "base",
           "step": 1, "stratum": "all", "cosine": 1, "sign_agreement": 1,
           "reinforced": {"jaccard": 1}, "suppressed": {"jaccard": None}}
    report = {"schema_version": 1, "plan_id": "duplicate", "similarities": [row, row]}
    with pytest.raises(ValueError, match="duplicate similarity"):
        render_report(write_report(tmp_path, report), tmp_path / "plots")
