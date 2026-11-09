"""Five-class selection and CPU integration checks; fixtures are not paper data."""

from __future__ import annotations

from copy import deepcopy
import csv
import json
from types import SimpleNamespace

import pytest
import torch

from scripts import chapter3_transfer_example as chapter
from tests.analysis.test_minimal_transfer import (
    TinyCausalModel,
    assert_state_equal,
    forward_logits,
    saved_state,
)
from xrl_analysis.mechanisms.contracts import group_advantages, save_groups
from xrl_analysis.output_dynamics import DIFFICULTY_ORDER, _write_jsonl_new
from xrl_analysis.sae.data import write_json


def group_fixture(model, difficulty_index, *, group_id=None, zero=False, extra_tokens=0):
    difficulty = DIFFICULTY_ORDER[difficulty_index]
    gid = group_id or f"g-{difficulty_index}-{difficulty}"
    rewards = [0.0 if zero else float(index % 2) for index in range(8)]
    advantages = group_advantages(rewards, chapter.ANALYSIS_CONTRACT)
    rows = []
    for index, advantage in enumerate(advantages):
        response = [2 + index % 2, (3 + difficulty_index) % 7, 6] + [4] * extra_tokens
        row = {
            "sample_id": f"synthetic-train-{difficulty_index}",
            "family_id": f"synthetic-train-family-{difficulty_index}",
            "group_id": gid,
            "trajectory_id": f"{gid}:{index}",
            "response_id": f"{gid}:{index}",
            "tokenizer_id": "synthetic-seven-token-vocabulary",
            "actor_id": "synthetic-unit-test-anchor",
            "reference_id": "synthetic-unit-test-anchor",
            "phase": "synthetic-unit-test-only",
            "rollout_seed": difficulty_index,
            "difficulty_initial": difficulty,
            "input_ids": [difficulty_index, 0] + response,
            "response_start": 2,
            "response_mask": [1] * len(response),
            "reward": rewards[index],
            "advantages": [float(advantage)] * len(response),
        }
        with torch.no_grad():
            logits = forward_logits(model, row)[0, 1:-1]
            labels = torch.tensor(response)
            row["old_log_probs"] = logits.log_softmax(-1).gather(1, labels[:, None]).squeeze(1).tolist()
        row["ref_log_probs"] = list(row["old_log_probs"])
        rows.append(row)
    return rows


@pytest.fixture
def cases():
    model = TinyCausalModel()
    groups, probes = {}, []
    for index, difficulty in enumerate(DIFFICULTY_ORDER):
        rows = group_fixture(model, index, zero=index == 0)
        groups[rows[0]["group_id"]] = rows
        probes.append({
            "response_id": f"synthetic-probe-{index}",
            "sample_id": f"synthetic-held-out-{index}",
            "family_id": f"synthetic-held-out-family-{index}",
            "tokenizer_id": "synthetic-seven-token-vocabulary",
            "difficulty_initial": difficulty,
            "input_ids": [index, 1, 2 + index % 2, 4, 6],
            "response_start": 2,
            "response_content_target_indices": [2, 3],
            "source_score": 0.0 if index == 0 else 1.0,
        })
    return model, groups, probes


@pytest.fixture
def prepared(cases, tmp_path):
    model, groups, probes = cases
    group_directory = tmp_path / "native-groups"
    save_groups(group_directory, [r for rows in groups.values() for r in rows], chapter.ANALYSIS_CONTRACT,
                {"synthetic_cpu_test": True, "not_paper_results": True})
    bank = tmp_path / "probes.jsonl"
    _write_jsonl_new(bank, probes)
    selection_path = tmp_path / "selection.json"
    arguments = SimpleNamespace(groups=[str(group_directory)], probe_bank=[str(bank)], probe_families=None,
                                max_length=32, output=str(selection_path))
    chapter.prepare(arguments)
    return model, chapter.load_selection(selection_path), selection_path, arguments


FOUR_CLASSES = ("hard", "frontier-hard", "frontier-easy", "easy")


@pytest.fixture
def prepared_four(cases, tmp_path):
    """Four-class variant without intractable: the remote rebuild uses real four-class records."""
    model, groups, probes = cases
    groups = {gid: rows for gid, rows in groups.items()
              if rows[0]["difficulty_initial"] != "intractable"}
    probes = [probe for probe in probes if probe["difficulty_initial"] != "intractable"]
    group_directory = tmp_path / "four-class-groups"
    save_groups(group_directory, [r for rows in groups.values() for r in rows], chapter.ANALYSIS_CONTRACT,
                {"synthetic_cpu_test": True, "not_paper_results": True, "classes": list(FOUR_CLASSES)})
    bank = tmp_path / "four-class-probes.jsonl"
    _write_jsonl_new(bank, probes)
    selection_path = tmp_path / "four-class-selection.json"
    arguments = SimpleNamespace(groups=[str(group_directory)], probe_bank=[str(bank)], probe_families=None,
                                max_length=32, classes=",".join(FOUR_CLASSES), output=str(selection_path))
    chapter.prepare(arguments)
    return model, chapter.load_selection(selection_path), selection_path, arguments


def test_selects_each_of_the_five_classes_once_and_keeps_shortest_zero_signal(cases):
    model, groups, probes = cases
    longer_nonzero = group_fixture(model, 0, group_id="alternative-intractable", extra_tokens=1)
    groups[longer_nonzero[0]["group_id"]] = longer_nonzero
    selected = chapter.select_cases(groups, probes, max_length=32)
    reversed_selection = chapter.select_cases(dict(reversed(list(groups.items()))), list(reversed(probes)), max_length=32)

    assert [g["rows"][0]["difficulty_initial"] for g in selected["groups"]] == list(DIFFICULTY_ORDER)
    assert [r["difficulty_initial"] for r in selected["probes"]] == list(DIFFICULTY_ORDER)
    assert all(len(g["rows"]) == 8 for g in selected["groups"])
    assert selected["groups"] == reversed_selection["groups"]
    assert selected["probes"] == reversed_selection["probes"]
    assert selected["groups"][0]["group_id"] == "g-0-intractable"
    assert all(r["advantages"] == [0.0] * 3 for r in selected["groups"][0]["rows"])


@pytest.mark.parametrize("missing_from", ["sources", "probes"])
def test_missing_intractable_fails_instead_of_relabeling_hard(cases, missing_from):
    _, groups, probes = cases
    if missing_from == "sources":
        groups.pop("g-0-intractable")
    else:
        probes = probes[1:]
    with pytest.raises(ValueError, match="class coverage incomplete.*intractable"):
        chapter.select_cases(groups, probes, max_length=32)


@pytest.mark.parametrize("overlap", ["sample_id", "family_id", "prompt"])
def test_source_is_isolated_from_entire_probe_bank_including_unselected_probes(cases, overlap):
    model, groups, probes = cases
    unused = deepcopy(probes[1])
    unused.update(response_id="unused-probe", sample_id="unused-sample", family_id="unused-family",
                  input_ids=[6, 1, 3, 4, 6, 4, 4], source_score=0.0)
    probes.append(unused)
    collision = group_fixture(model, 1, group_id="a-collision")
    for row in collision:
        if overlap == "prompt":
            row["input_ids"][:2] = unused["input_ids"][:2]
        else:
            row[overlap] = unused[overlap]
    groups["a-collision"] = collision

    selected = chapter.select_cases(groups, probes, max_length=32)
    assert selected["groups"][1]["group_id"] == "g-1-hard"
    assert "unused-probe" not in {r["response_id"] for r in selected["probes"]}
    assert selected["excluded"]["source_overlaps_probe_bank"] == 1


def test_probe_with_unknown_correctness_is_allowed_and_preserved(cases):
    _, groups, probes = cases
    probes[0]["source_score"] = None
    selected = chapter.select_cases(groups, probes, max_length=32)
    assert selected["probes"][0]["source_score"] is None


def test_prepare_native_groups_freezes_selection_and_rejects_tampering_and_overwrite(prepared, tmp_path):
    _, selection, path, arguments = prepared
    assert len(selection["groups"]) == len(selection["probes"]) == 5
    assert selection["input_groups"][0]["artifact_id"]
    original_bytes = path.read_bytes()
    with pytest.raises(FileExistsError):
        chapter.prepare(arguments)
    assert path.read_bytes() == original_bytes

    corrupted = deepcopy(selection)
    corrupted["probes"][0]["source_score"] = 1.0
    tampered = tmp_path / "tampered-selection.json"
    write_json(tampered, corrupted)
    with pytest.raises(ValueError, match="fingerprint"):
        chapter.load_selection(tampered)


def test_cpu_experiment_has_25_pairs_20_calibrations_and_restores_exact_anchor(prepared, tmp_path):
    model, selection, _, _ = prepared
    model.train()
    model.embedding.eval()
    model.output.bias.requires_grad_(False)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.23)
    state = saved_state(model)
    report = chapter.experiment(model, selection, learning_rate=0.01, noise_floor=1e-7, log=lambda _: None)
    assert_state_equal(model, *state)

    assert len(report["sources"]) == 5
    assert len(report["pairs"]) == 25
    assert len({(r["group_id"], r["response_id"]) for r in report["pairs"]}) == 25
    assert report["calibrated_source_count"] == 2
    assert len(report["calibration"]) == 20
    assert {r["source_difficulty"] for r in report["calibration"]} == {"hard", "frontier-hard"}
    assert {r["learning_rate"] for r in report["calibration"]} == {0.01, 0.005}
    assert {r["step_factor"] for r in report["calibration"]} == {1.0, 0.5}
    zero_pairs = [r for r in report["pairs"] if r["source_difficulty"] == "intractable"]
    assert len(zero_pairs) == 5
    assert all(r["S"] == 0 and r["kappa"] is None and r["predicted_delta"] == 0 for r in zero_pairs)
    assert all(r["actual_delta"] is None for r in zero_pairs)
    assert all(r["actual_delta"] is not None for r in report["pairs"]
               if r["source_difficulty"] in {"hard", "frontier-hard"})
    for pair in report["pairs"]:
        if pair["S"]:
            assert pair["predicted_delta"] == pytest.approx(0.01 * pair["S"] * pair["kappa"], abs=1e-12)

    report["scope"] = "SYNTHETIC CPU TEST ONLY: " + report["scope"]
    output = tmp_path / "test-only-report"
    chapter.write_report(output, report)
    with (output / "pairs.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 25
    assert all(r["kappa"] == "" and r["actual_delta"] == "" for r in pairs if r["source_difficulty"] == "intractable")
    assert "SYNTHETIC CPU TEST ONLY" in (output / "report.md").read_text()
    report_bytes = (output / "report.json").read_bytes()
    with pytest.raises(FileExistsError):
        chapter.write_report(output, report)
    assert (output / "report.json").read_bytes() == report_bytes


def test_cli_prepare_and_model_injected_run_complete_and_refuse_existing_output(prepared, tmp_path, monkeypatch):
    from xrl_analysis.sae import model_io

    model, selection, _, arguments = prepared
    cli_selection = tmp_path / "cli-selection.json"
    assert chapter.main(["prepare", "--groups", arguments.groups[0], "--probe-bank", arguments.probe_bank[0],
                         "--max-length", "32", "--output", str(cli_selection)]) == 0
    monkeypatch.setattr(model_io, "model_fingerprint", lambda _: selection["actor_id"])
    monkeypatch.setattr(model_io, "local_model", lambda *args, **kwargs: model)
    output = tmp_path / "synthetic-cli-output"
    state = saved_state(model)
    argv = ["run", "--selection", str(cli_selection), "--model", str(tmp_path / "injected-tiny-model"),
            "--device", "cpu", "--learning-rate", "0.01", "--no-plot", "--output", str(output)]
    assert chapter.main(argv) == 0
    assert_state_equal(model, *state)
    report = json.loads((output / "report.json").read_text())
    assert report["selection_id"] == chapter.load_selection(cli_selection)["selection_id"]
    assert len(report["pairs"]) == 25
    assert len(report["calibration"]) == 20
    original = (output / "report.json").read_bytes()
    with pytest.raises(SystemExit) as caught:
        chapter.main(argv)
    assert caught.value.code == 2
    assert (output / "report.json").read_bytes() == original


def test_four_class_selection_prepare_and_experiment(prepared_four, tmp_path):
    model, selection, selection_path, arguments = prepared_four
    assert selection["classes"] == list(FOUR_CLASSES)
    assert [g["rows"][0]["difficulty_initial"] for g in selection["groups"]] == list(FOUR_CLASSES)
    assert [p["difficulty_initial"] for p in selection["probes"]] == list(FOUR_CLASSES)
    reloaded = chapter.load_selection(selection_path)
    assert reloaded == selection

    model.eval()
    report = chapter.experiment(model, selection, learning_rate=0.01, noise_floor=1e-7, log=lambda _: None)
    assert len(report["sources"]) == 4
    assert len(report["pairs"]) == 16
    assert len({(r["group_id"], r["response_id"]) for r in report["pairs"]}) == 16
    assert report["calibrated_source_count"] == 2
    assert len(report["calibration"]) == 16
    assert {r["source_difficulty"] for r in report["calibration"]} == {"hard", "frontier-hard"}
    assert all(r["S"] > 0 and r["kappa"] is not None for r in report["pairs"])

    report["scope"] = "SYNTHETIC CPU TEST ONLY: " + report["scope"]
    output = tmp_path / "four-class-report"
    chapter.write_report(output, report)
    with (output / "matrix_kappa.csv").open(newline="") as stream:
        matrix = list(csv.DictReader(stream))
    assert [row["source"] for row in matrix] == list(FOUR_CLASSES)
    assert all(set(row) == {"source", *FOUR_CLASSES} for row in matrix)
    assert "4-by-4" in (output / "report.md").read_text()


@pytest.mark.parametrize("value", ["hard,hard", "easy,hard", "easy,,hard", "intractable,", ""])
def test_parse_classes_rejects_reordering_duplicates_and_empty(value):
    with pytest.raises(ValueError, match="classes"):
        chapter.parse_classes(value)


def test_parse_classes_accepts_canonical_subsequences():
    assert chapter.parse_classes(None) == list(DIFFICULTY_ORDER)
    assert chapter.parse_classes(",".join(FOUR_CLASSES)) == list(FOUR_CLASSES)
    assert chapter.parse_classes("frontier-hard") == ["frontier-hard"]
    assert chapter.parse_classes(" intractable , easy ") == ["intractable", "easy"]


def test_cli_prepare_with_classes_and_injected_model_runs_four_by_four(prepared_four, tmp_path, monkeypatch):
    from xrl_analysis.sae import model_io

    model, selection, _, arguments = prepared_four
    cli_selection = tmp_path / "cli-four-class-selection.json"
    assert chapter.main(["prepare", "--groups", arguments.groups[0], "--probe-bank", arguments.probe_bank[0],
                         "--classes", ",".join(FOUR_CLASSES), "--max-length", "32",
                         "--output", str(cli_selection)]) == 0
    reloaded = chapter.load_selection(cli_selection)
    assert reloaded["classes"] == list(FOUR_CLASSES) and reloaded["selection_id"] == selection["selection_id"]
    monkeypatch.setattr(model_io, "model_fingerprint", lambda _: selection["actor_id"])
    monkeypatch.setattr(model_io, "local_model", lambda *args, **kwargs: model)
    output = tmp_path / "synthetic-cli-four-output"
    argv = ["run", "--selection", str(cli_selection), "--model", str(tmp_path / "injected-tiny-model"),
            "--device", "cpu", "--learning-rate", "0.01", "--no-plot", "--output", str(output)]
    assert chapter.main(argv) == 0
    report = json.loads((output / "report.json").read_text())
    assert len(report["pairs"]) == 16 and len(report["calibration"]) == 16
    assert [g["rows"][0]["difficulty_initial"] for g in json.loads((output / "selection.json").read_text())["groups"]] == list(FOUR_CLASSES)


def test_load_selection_rejects_tampered_classes(prepared, tmp_path):
    # Editing "classes" in a frozen five-class artifact breaks the selection
    # fingerprint before any structural defaulting can reinterpret it.
    _, _, selection_path, _ = prepared
    tampered = json.loads(selection_path.read_text())
    tampered["classes"] = list(FOUR_CLASSES)
    path = tmp_path / "tampered-classes-selection.json"
    write_json(path, tampered)
    with pytest.raises(ValueError, match="fingerprint"):
        chapter.load_selection(path)


def test_plot_smoke_uses_synthetic_cpu_results_only(prepared, tmp_path, monkeypatch):
    # Keep plotting independent from essential numerical/CLI checks when the
    # local optional renderer or its Pillow dependency has not been installed.
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib-cache"))
    pytest.importorskip("matplotlib", reason="optional plotting runtime is unavailable", exc_type=ImportError)
    model, selection, _, _ = prepared
    report = chapter.experiment(model, selection, learning_rate=0.01, log=lambda _: None)
    report["scope"] = "SYNTHETIC CPU TEST ONLY: " + report["scope"]
    output = tmp_path / "test-only-figure"
    output.mkdir()
    chapter.plot_report(report, output)
    assert (output / "transfer_example.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "<svg" in (output / "transfer_example.svg").read_text()
