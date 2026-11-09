"""Training-plan integration with real tiny artifacts and CPU calibration.

The permissive calibration tolerances below are explicit test fixture settings,
not scientific acceptance thresholds. No full training or GPU job is executed.
"""
from __future__ import annotations

import copy
import json
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.analysis.test_mechanisms import bank_fixture, dictionary_fixture, group_fixture, tiny_model
from xrl_analysis.chapter5 import runner
from xrl_analysis.chapter5.artifacts import load_result
from xrl_analysis.chapter5.plan import build_plan, freeze
from xrl_analysis.mechanisms.__main__ import main as mechanisms_main
from xrl_analysis.mechanisms.__main__ import parser as mechanisms_parser
from xrl_analysis.mechanisms.contracts import LossContract, save_groups
from xrl_analysis.mechanisms.targets import FeatureTarget, TargetSpec
from xrl_analysis.mechanisms.updates import OptimizerSpec
from xrl_analysis.output_dynamics import _write_jsonl_new
from xrl_analysis.sae.__main__ import parser as sae_parser
from xrl_analysis.sae.data import write_json
from xrl_analysis.sae.dictionary import load_dictionary, save_dictionary
from xrl_analysis.sae.model_io import model_fingerprint


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def training_inputs(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    inputs, output = tmp_path / "inputs", tmp_path / "run"
    inputs.mkdir()
    model = tiny_model()
    model.save_pretrained(inputs / "anchor", safe_serialization=True)
    anchor_id = model_fingerprint(inputs / "anchor")
    rows, manifest = bank_fixture()
    _write_jsonl_new(inputs / "bank" / "bank.jsonl", rows)
    write_json(inputs / "bank" / "manifest.json", manifest)
    dictionary = dictionary_fixture(rows)
    (inputs / "dictionary").mkdir()
    save_dictionary(inputs / "dictionary",
                    {key: getattr(dictionary, key) for key in ("W_enc", "W_dec", "b_enc", "b_dec", "threshold")},
                    np.zeros(8), 2., {"bank_id": manifest["bank_id"], "hook": "model.layers.0"})
    dictionary = load_dictionary(inputs / "dictionary")
    target = FeatureTarget(dictionary, rows, TargetSpec((0,), split="discovery"))
    write_json(inputs / "target.json", target.definition)
    contract = LossContract(group_size=2)
    optimizer = OptimizerSpec(kind="sgd", lr=.001, grad_clip=100., weight_decay=.01)
    write_json(inputs / "mechanism.json", {"loss": asdict(contract), "optimizer": asdict(optimizer),
                                           "sampling": {"max_length": 32, "max_new_tokens": 3}})
    tokenizer = Tokenizer(WordLevel({str(i): i for i in range(32)}, unk_token="0"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0", eos_token="31", pad_token="0")
    fast.save_pretrained(inputs / "tokenizer")
    for directory, phase, seed in (("screening-groups", "screening", 5), ("calibration-groups", "calibration", 6)):
        group = group_fixture(model, contract, phase=phase, seed=seed, actor_id=anchor_id)
        for row in group:
            row["reference_id"] = anchor_id
            row["ref_log_probs"] = list(row["old_log_probs"])
        save_groups(inputs / directory, group, contract, {"test_fixture": True})
    common = ["--model", str(inputs / "anchor"), "--bank", str(inputs / "bank"),
              "--dictionary", str(inputs / "dictionary"), "--target", str(inputs / "target.json"),
              "--config", str(inputs / "mechanism.json"), "--max-length", "32"]
    assert mechanisms_main(["score", *common, "--groups", str(inputs / "screening-groups"),
                            "--output", str(inputs / "screening.json")]) == 0
    train = {"sample_id": "train", "family_id": "train-family", "tokenizer_id": "tiny",
             "difficulty_initial": "frontier-hard", "prompt_ids": [20, 21], "ground_truth": "12"}
    _write_jsonl_new(inputs / "train.jsonl", [train])
    evaluation = [{key: row[key] for key in ("sample_id", "family_id", "tokenizer_id", "difficulty_initial")} |
                  {"prompt_ids": row["input_ids"][:row["response_start"]], "ground_truth": "0"}
                  for row in rows if row["split"] == "validation"]
    _write_jsonl_new(inputs / "evaluation.jsonl", evaluation)
    config = {
        "schema_version": 1, "name": "tiny-controlled-training", "bank": str(inputs / "bank"),
        "dictionary": str(inputs / "dictionary"), "tokenizer": str(inputs / "tokenizer"),
        "mechanism_config": str(inputs / "mechanism.json"), "target": str(inputs / "target.json"),
        "reference": str(inputs / "anchor"), "split": "validation", "device": "cpu", "max_length": 32,
        "scales": [0., .5, 1.], "noop_tolerance": 1e-6,
        "selection_note": "Prespecified synthetic target/control for CPU integration testing.",
        "statistics": {"draws": 100, "seed": 1},
        "feature_sets": [{"id": "target", "role": "target", "features": [0]},
                         {"id": "control", "role": "control", "features": [1]}],
        "checkpoints": [{"id": "anchor", "model": str(inputs / "anchor"), "kind": "base",
                         "arm": "base", "seed": 0, "trainer_step": 0}],
        "contrasts": [{"id": "positive-vs-anchor", "left": "positive-step-1", "right": "anchor"}],
        "restorations": [{"checkpoint": "positive-step-1", "donor": "anchor"}],
        "generation": {"prompts": str(inputs / "evaluation.jsonl"), "exclude_prompts": [],
                       "samples_per_prompt": 1, "seeds": [17]},
        "training": {
            "anchor": str(inputs / "anchor"), "screening_report": str(inputs / "screening.json"),
            "calibration_groups": str(inputs / "calibration-groups"), "steps": 1, "doses": [0, 1],
            "calibration_criteria": {"min_groups": 1, "min_informative_groups": {"total": 1, "task_zero": 0},
                                     "signal_floor": 1e-12, "min_sign_agreement": 0.,
                                     "absolute_tolerance": 1., "relative_tolerance": 1.},
            "branches": [{"id": name, "condition": condition, "prompts": str(inputs / "train.jsonl"),
                          "prompt_id": "train", "seed": 42}
                         for name, condition in (("positive", "total"), ("null", "task-zero"), ("noop", "no-update"))],
        },
    }
    source = tmp_path / "requested.json"
    source.write_text(json.dumps(config))
    return SimpleNamespace(config=config, source=source, root=output, inputs=inputs, rows=rows,
                           target=target.definition, anchor_id=anchor_id, contract=contract)


@pytest.fixture
def calibration_dispatch(monkeypatch):
    calls = []

    def dispatch(argv, *, shell, cwd, stdout, stderr):
        assert not shell and argv[1:3] == ["-m", "xrl_analysis.mechanisms"]
        assert argv[3] == "calibrate", "tests must not start a training or generation job"
        calls.append(list(argv))
        with redirect_stdout(stdout):
            code = mechanisms_main(argv[3:])
        return SimpleNamespace(returncode=code)

    monkeypatch.setattr(runner.subprocess, "run", dispatch)
    return calls


def test_training_plan_connects_real_inputs_checkpoints_and_every_readout(training_inputs):
    source = training_inputs
    plan = build_plan(source.config, source.source.parent, source.root)
    assert not source.root.exists()
    assert plan["generation_audit"]["status"] == "complete"
    assert plan["generation"]["exclude_prompts"] == [str(source.inputs / "train.jsonl")]
    checkpoints = {cp["id"]: cp for cp in plan["checkpoints"]}
    assert set(checkpoints) == {"anchor", "positive-step-0", "positive-step-1", "null-step-0",
                               "null-step-1", "noop-step-0", "noop-step-1"}
    completed = set()
    for job in plan["jobs"]:
        assert set(job["dependencies"]) <= completed
        completed.add(job["job_id"])
        command = runner.job_command(plan, job)
        if job["kind"] in ("calibration", "train", "generation"):
            args = mechanisms_parser().parse_args(command[3:])
        else:
            args = sae_parser().parse_args(command[3:])
        assert args.max_length == 32
        if job["kind"] in ("calibration", "train"):
            assert args.model == str(source.inputs / "anchor")
            assert args.target == str(source.inputs / "target.json")
            assert args.config == str(source.inputs / "mechanism.json")
        if job["kind"] == "calibration":
            assert args.groups == str(source.inputs / "calibration-groups")
        elif job["kind"] == "train":
            assert args.reference == str(source.inputs / "anchor") and args.seed == 42
        elif job["kind"] in ("fixed", "generation"):
            checkpoint = checkpoints[job["checkpoint"]]
            assert str(args.model) == checkpoint["model"]
            assert set(checkpoint["dependencies"]) <= set(job["dependencies"])
            if job["kind"] == "generation":
                assert args.exclude_prompts == [str(source.inputs / "train.jsonl")]
    for name, checkpoint in checkpoints.items():
        assert len([j for j in plan["jobs"] if j["kind"] == "generation" and j["checkpoint"] == name]) == 7
        assert len([j for j in plan["jobs"] if j["kind"] == "fixed" and j["checkpoint"] == name
                    and not j.get("donor")]) == 7
        if name != "anchor":
            assert Path(checkpoint["model"]).parent.name == f"step_{checkpoint['trainer_step']}"
            assert checkpoint["dependencies"] == [f"train-{checkpoint['arm']}"]
    assert str(source.inputs / "target.json") in plan["inputs"]
    assert str(source.inputs / "calibration-groups") in plan["inputs"]


@pytest.mark.parametrize("change", ["old-seed", "screening-target", "reference", "loss", "frozen-target"])
def test_training_preflight_rejects_incompatible_real_artifacts(training_inputs, change):
    source = training_inputs
    if change in ("old-seed", "screening-target", "reference"):
        path = source.inputs / "screening.json"
        report = json.loads(path.read_text())
        if change == "old-seed":
            report["group_records"][0]["rollout_seed"] = 6
        elif change == "screening-target":
            report["target"]["target_id"] = "different-target"
        else:
            report["reference_id"] = "different-reference"
        path.write_text(json.dumps(report))
    elif change == "loss":
        path = source.inputs / "mechanism.json"
        mechanism = json.loads(path.read_text())
        mechanism["loss"]["clip_low"] = .1
        path.write_text(json.dumps(mechanism))
    else:
        path = source.inputs / "target.json"
        target = json.loads(path.read_text())
        target["spec"]["features"] = [2]
        path.write_text(json.dumps(target))
    with pytest.raises(ValueError, match="independent|provenance|loss contract|target definition"):
        build_plan(source.config, source.source.parent, source.root)
    assert not source.root.exists()


@pytest.mark.parametrize("overlap", ["sample_id", "family_id", "prompt_ids"])
def test_training_preflight_rejects_bank_overlap_by_every_identity(training_inputs, overlap):
    source = training_inputs
    path = source.inputs / "train.jsonl"
    prompt = json.loads(path.read_text())
    bank = next(row for row in source.rows if row["split"] == "validation")
    prompt[overlap] = bank["input_ids"][:bank["response_start"]] if overlap == "prompt_ids" else bank[overlap]
    path.write_text(json.dumps(prompt) + "\n")
    with pytest.raises(ValueError, match="overlaps observation bank"):
        build_plan(source.config, source.source.parent, source.root)


def test_runner_accepts_real_cpu_calibration_and_verifies_resume(training_inputs, calibration_dispatch):
    source = training_inputs
    plan = freeze(source.source, source.root)
    result = runner.run(source.root, kinds=["calibration"])
    assert result["complete"] and result["executed"] == 1
    job = next(job for job in plan["jobs"] if job["kind"] == "calibration")
    envelope = load_result(source.root, plan, job)
    report = envelope["result"]
    assert report["target"]["target_id"] == source.target["target_id"]
    assert report["model_fingerprint"] == source.anchor_id
    assert report["loss_contract"] == asdict(source.contract)
    assert report["optimizer_initialization"] == "common fresh restart"
    assert report["records"][0]["rollout_seed"] == 6
    assert set(report["records"][0]["branches"]) == {"total", "task_zero", "task_conditional"}
    assert report["chapter5_calibration_gate"]["passed"]
    assert not (source.root / "training" / "branches").exists()
    resumed = runner.run(source.root, kinds=["calibration"])
    assert resumed["executed"] == 0 and resumed["verified_completed"] == 1
    assert len(calibration_dispatch) == 1


def test_failed_calibration_gate_blocks_all_real_training_jobs(training_inputs, calibration_dispatch):
    source = training_inputs
    config = copy.deepcopy(source.config)
    config["training"]["calibration_criteria"]["min_groups"] = 2
    source.source.write_text(json.dumps(config))
    freeze(source.source, source.root)
    with pytest.raises(ValueError, match="calibration criteria failed"):
        runner.run(source.root, kinds=["train"])
    assert len(calibration_dispatch) == 1
    assert not (source.root / "training" / "branches").exists()
    assert not (source.root / "results" / "training-calibration.json").exists()
    assert not (source.root / ".run.lock").exists()
