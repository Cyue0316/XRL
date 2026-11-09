"""Real tiny-Qwen fixed-text pipeline, with local CLI dispatch and no GPU/network."""
from __future__ import annotations

import copy
import json
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from xrl_analysis.chapter5 import runner
from xrl_analysis.chapter5.artifacts import load_plan, load_result, read_json, save_result, seal
from xrl_analysis.chapter5.controls import select_controls
from xrl_analysis.chapter5.plan import build_plan, freeze
from xrl_analysis.mechanisms.__main__ import parser as mechanism_parser
from xrl_analysis.output_dynamics import _write_jsonl_new
from xrl_analysis.sae.__main__ import main as sae_main
from xrl_analysis.sae.data import ActivationCache, freeze_bank, write_json
from xrl_analysis.sae.dictionary import load_dictionary, save_dictionary


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny_inputs(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    raw, assignments = [], []
    for i, split in enumerate(("fit", "discovery", "validation", "validation", "confirmation")):
        sample = f"q{i}"
        assignments.append({"sample_id": sample, "family_id": f"family-{i}", "split": split})
        for j in range(3 if i == 2 else 1):
            raw.append({"sample_id": sample, "response_id": f"{sample}-{j}", "tokenizer_id": "tiny",
                        "difficulty_initial": "easy" if i == 3 else "frontier-hard", "response_start": 2,
                        "input_ids": [i + 1, 9, 12 + j, 17, 18, 19], "source_score": j % 2})
    rows, manifest = freeze_bank(raw, assignments, max_positions=8)
    bank = tmp_path / "inputs" / "bank"
    bank.mkdir(parents=True)
    _write_jsonl_new(bank / "bank.jsonl", rows)
    write_json(bank / "manifest.json", manifest)
    dictionary = tmp_path / "inputs" / "dictionary"
    dictionary.mkdir()
    state = {"W_enc": torch.eye(8), "W_dec": torch.eye(8), "b_enc": torch.full((8,), 3.),
             "b_dec": torch.zeros(8), "threshold": torch.tensor(.001)}
    save_dictionary(dictionary, state, np.zeros(8, dtype=np.float32), np.float32(1.),
                    {"bank_id": manifest["bank_id"], "hook": "model.layers.0"})
    torch.manual_seed(11)
    config = Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                        eos_token_id=31, pad_token_id=0, bos_token_id=1)
    config._attn_implementation = "eager"
    model = Qwen2ForCausalLM(config).float().eval()
    base, rl = tmp_path / "inputs" / "base", tmp_path / "inputs" / "rl"
    model.save_pretrained(base, safe_serialization=True)
    with torch.no_grad():
        model.model.embed_tokens.weight.add_(.02 * torch.randn_like(model.model.embed_tokens.weight))
    model.save_pretrained(rl, safe_serialization=True)
    requested = {"schema_version": 1, "name": "tiny-feature-pilot", "bank": str(bank),
                 "dictionary": str(dictionary), "split": "validation", "max_length": 32,
                 "scales": [0, .5, 1], "noop_tolerance": 0., "selection_note": "Prespecified synthetic feature/control IDs.",
                 "statistics": {"draws": 100, "seed": 6},
                 "feature_sets": [{"id": "target", "role": "target", "features": [0]},
                                  {"id": "control", "role": "control", "features": [1]}],
                 "checkpoints": [{"id": "base", "model": str(base), "kind": "base", "arm": "base", "seed": 0, "trainer_step": 0},
                                 {"id": "rl", "model": str(rl), "kind": "rl", "arm": "positive", "seed": 42, "trainer_step": 4}],
                 "contrasts": [{"id": "rl-vs-base", "left": "rl", "right": "base"}],
                 "restorations": [{"checkpoint": "rl", "donor": "base"}]}
    source = tmp_path / "requested.json"
    source.write_text(json.dumps(requested))
    return SimpleNamespace(config=requested, source=source, rows=rows, bank=bank, dictionary=dictionary,
                           root=tmp_path / "run", base=base, rl=rl)


@pytest.fixture
def local_dispatch(monkeypatch):
    calls = []

    def dispatch(argv, *, shell, cwd, stdout, stderr):
        assert not shell and argv[1:3] == ["-m", "xrl_analysis.sae"]
        calls.append(list(argv))
        # Keep the real model load, forward, hidden-state patch and raw artifact IO.
        with redirect_stdout(stdout):
            code = sae_main(argv[3:])
        return SimpleNamespace(returncode=code)

    monkeypatch.setattr(runner.subprocess, "run", dispatch)
    return SimpleNamespace(calls=calls, dispatch=dispatch)


def test_real_freeze_run_restore_summarize_and_verified_resume(tiny_inputs, local_dispatch):
    inputs = tiny_inputs
    plan = freeze(inputs.source, inputs.root)
    assert any(job["kind"] == "cache" for job in plan["jobs"])
    result = runner.run(inputs.root)
    assert result["complete"] and result["executed"] == len(plan["jobs"])
    assert len(local_dispatch.calls) == len(plan["jobs"])
    by_id = {job["job_id"]: job for job in plan["jobs"]}
    results = [load_result(inputs.root, plan, job) for job in plan["jobs"] if job["kind"] == "fixed"]
    for envelope in results:
        job, report = envelope["job"], envelope["result"]
        assert len(report["records"]) == 4  # three responses for q2, one for q3
        if job["condition"] == "noop" or (job["scale"] == 1 and not job.get("donor")):
            assert all(row["delta_ce"] == 0. for row in report["records"])
    ablated = next(e for e in results if e["job"]["checkpoint"] == "rl" and e["job"]["feature_set"] == "target"
                   and e["job"]["condition"] == "scale-0")
    assert any(abs(row["delta_ce"]) > 1e-7 for row in ablated["result"]["records"])
    restored = [e for e in results if e["job"].get("donor")]
    assert len(restored) == 2 and all(e["result"]["donor_cache_id"] for e in restored)
    assert any(abs(row["delta_ce"]) > 1e-7 for row in restored[0]["result"]["records"])
    summary = runner.summarize_run(inputs.root, inputs.root / "summary")
    for effects in summary["job_effects"]:
        report = next(e["result"] for e in results if e["job"]["job_id"] == effects["job_id"])
        question_means = []
        for sample in ("q2", "q3"):
            expected = np.mean([r["changed_mean_logp"] - r["baseline_mean_logp"]
                                for r in report["records"] if r["sample_id"] == sample])
            actual = next(r["effect"] for r in effects["question_records"] if r["sample_id"] == sample)
            assert actual == pytest.approx(expected)
            question_means.append(expected)
        assert effects["effects"]["overall"]["questions"] == 2
        assert effects["effects"]["overall"]["mean"] == pytest.approx(np.mean(question_means))
    assert (inputs.root / "summary" / "question_effects.csv").is_file()
    resumed = runner.run(inputs.root)
    assert resumed["executed"] == 0 and resumed["verified_completed"] == len(by_id)
    assert len(local_dispatch.calls) == len(plan["jobs"])
    assert not (inputs.root / ".run.lock").exists()

    donor = next(c for c in plan["checkpoints"] if c["id"] == "base")
    controls = select_controls(load_dictionary(inputs.dictionary), ActivationCache(donor["cache"]), [0],
                               count=2, split="discovery", norm_ratio=1., firing_ratio=1.)
    selected = [f for s in controls["feature_sets"] for f in s["features"]]
    assert len(selected) == len(set(selected)) == 3
    assert all(m["target_norm"] == m["control_norm"] and m["target_firing"] == m["control_firing"]
               for m in controls["matches"])
    assert controls["questions"] == 1 and controls["split"] == "discovery"


def test_frozen_input_raw_result_and_envelope_tampering_are_rejected(tiny_inputs, local_dispatch):
    inputs = tiny_inputs
    plan = freeze(inputs.source, inputs.root)
    runner.run(inputs.root, max_jobs=1)
    job = plan["jobs"][0]
    raw = Path(job["output"])
    original = raw.read_bytes()
    raw.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="raw artifact changed"):
        runner.run(inputs.root)
    raw.write_bytes(original)
    envelope_path = inputs.root / "results" / f"{job['job_id']}.json"
    envelope = read_json(envelope_path)
    envelope["result"]["records"][0]["changed_mean_logp"] += 1
    envelope_path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="modified artifact"):
        runner.run(inputs.root)
    assert len(local_dispatch.calls) == 1
    weights = inputs.base / "model.safetensors"
    with weights.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="input changed after freeze"):
        load_plan(inputs.root)


def test_failed_partial_output_requires_explicit_retry_and_is_archived(tiny_inputs, local_dispatch, monkeypatch):
    inputs = tiny_inputs
    plan = freeze(inputs.source, inputs.root)
    output = Path(plan["jobs"][0]["output"])

    def fail(argv, **kwargs):
        Path(argv[argv.index("--output") + 1]).write_text('{"incomplete":true}')
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(runner.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="failed with exit 3"):
        runner.run(inputs.root, max_jobs=1)
    assert output.is_file() and not (inputs.root / ".run.lock").exists()
    monkeypatch.setattr(runner.subprocess, "run", local_dispatch.dispatch)
    with pytest.raises(FileExistsError, match="retry-failed"):
        runner.run(inputs.root, max_jobs=1)
    assert not local_dispatch.calls
    result = runner.run(inputs.root, max_jobs=1, retry_failed=True)
    assert result["executed"] == 1 and not result["complete"]
    archived = list((inputs.root / "failed").iterdir())
    assert len(archived) == 1 and read_json(archived[0]) == {"incomplete": True}
    assert read_json(output)["mode"] == "noop"


@pytest.mark.parametrize("escape", ["output-path", "raw-symlink"])
def test_runtime_output_paths_cannot_escape_frozen_root(tiny_inputs, local_dispatch, escape):
    inputs = tiny_inputs
    plan = freeze(inputs.source, inputs.root)
    outside = inputs.root.parent / "outside"
    outside.mkdir()
    if escape == "output-path":
        altered = copy.deepcopy(plan)
        altered.pop("plan_id")
        altered["jobs"][0]["output"] = str(outside / "escaped.json")
        (inputs.root / "plan.json").write_text(json.dumps(seal(altered, "plan_id")))
    else:
        (inputs.root / "raw").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        runner.run(inputs.root)
    assert not list(outside.iterdir()) and not local_dispatch.calls
    assert not (inputs.root / ".run.lock").exists()


@pytest.mark.parametrize("folder", ["results", "logs", "states", "failed"])
def test_runtime_side_paths_reject_external_symlinks_without_external_writes(tiny_inputs, local_dispatch, folder):
    inputs = tiny_inputs
    plan = freeze(inputs.source, inputs.root)
    outside = inputs.root.parent / f"outside-{folder}"
    outside.mkdir()
    (inputs.root / folder).symlink_to(outside, target_is_directory=True)
    kwargs = {"max_jobs": 1}
    if folder == "states":
        kwargs["kinds"] = ["cache"]
    if folder == "failed":
        partial = Path(plan["jobs"][0]["output"])
        partial.parent.mkdir()
        partial.write_text('{"partial":true}')
        kwargs["retry_failed"] = True
    with pytest.raises(ValueError, match="escape"):
        runner.run(inputs.root, **kwargs)
    if folder == "results":
        # These helpers also enforce the boundary when called independently of
        # the scheduler, including a read where the external file is absent.
        with pytest.raises(ValueError, match="escape"):
            save_result(inputs.root, plan, plan["jobs"][0], {"synthetic": True})
        with pytest.raises(ValueError, match="escape"):
            load_result(inputs.root, plan, plan["jobs"][0])
    if folder == "failed":
        assert read_json(partial) == {"partial": True}
    assert not list(outside.iterdir()) and not local_dispatch.calls
    assert not (inputs.root / ".run.lock").exists()


@pytest.mark.parametrize("kinds", [[], (), ["unknown"], ["fixed", "unknown"]])
def test_runtime_rejects_empty_or_unknown_job_kinds_before_starting(tiny_inputs, local_dispatch, kinds):
    inputs = tiny_inputs
    freeze(inputs.source, inputs.root)
    with pytest.raises(ValueError, match="supported job kinds"):
        runner.run(inputs.root, kinds=kinds)
    assert not local_dispatch.calls
    assert not (inputs.root / ".run.lock").exists()


def generation_config(inputs):
    config = copy.deepcopy(inputs.config)
    tokenizer = inputs.root.parent / "inputs" / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("{}")
    mechanism = inputs.root.parent / "inputs" / "generation-config.json"
    mechanism.write_text(json.dumps({"sampling": {"max_new_tokens": 4, "max_length": 32}}))
    prompts = []
    seen = set()
    for row in inputs.rows:
        if row["split"] != "validation" or row["sample_id"] in seen:
            continue
        seen.add(row["sample_id"])
        prompts.append({key: row[key] for key in ("sample_id", "family_id", "tokenizer_id", "difficulty_initial")} |
                       {"prompt_ids": row["input_ids"][:row["response_start"]], "ground_truth": "0"})
    eval_path = inputs.root.parent / "inputs" / "evaluation.jsonl"
    train_path = inputs.root.parent / "inputs" / "training.jsonl"
    _write_jsonl_new(eval_path, prompts)
    _write_jsonl_new(train_path, [{"sample_id": "train", "family_id": "train-family", "tokenizer_id": "tiny",
                                 "difficulty_initial": "easy", "prompt_ids": [28, 29], "ground_truth": "0"}])
    config.update(tokenizer=str(tokenizer), mechanism_config=str(mechanism),
                  generation={"prompts": str(eval_path), "exclude_prompts": [str(train_path)],
                              "samples_per_prompt": 2, "seeds": [17, 19]})
    return config


def test_generation_jobs_parse_and_validate_heldout_before_any_execution(tiny_inputs, local_dispatch):
    inputs = tiny_inputs
    config = generation_config(inputs)
    plan = build_plan(config, inputs.source.parent, inputs.root)
    assert plan["generation_audit"]["status"] == "complete"
    assert plan["generation_audit"]["questions"] == 2
    generation_jobs = [job for job in plan["jobs"] if job["kind"] == "generation"]
    assert len(generation_jobs) == 2 * 2 * (1 + 2 * 3)
    for job in generation_jobs:
        command = runner.job_command(plan, job)
        args = mechanism_parser().parse_args(command[3:])
        assert args.command == "generate-eval" and args.bank == str(inputs.bank) and args.split == "validation"
        assert args.exclude_prompts == config["generation"]["exclude_prompts"]
        assert args.seed == job["seed"] and args.samples_per_prompt == 2
        assert args.feature_scale == job["scale"]
    assert not local_dispatch.calls
    missing = copy.deepcopy(config)
    missing["generation"]["exclude_prompts"] = []
    with pytest.raises(ValueError, match="explicit training-prompt exclusion"):
        build_plan(missing, inputs.source.parent, inputs.root)
    wrong_split = copy.deepcopy(config)
    wrong_split["split"] = "confirmation"
    with pytest.raises(ValueError, match="not in bank split"):
        build_plan(wrong_split, inputs.source.parent, inputs.root)
    Path(config["generation"]["exclude_prompts"][0]).write_text("")
    with pytest.raises(ValueError, match="audit|exclusion|training"):
        build_plan(config, inputs.source.parent, inputs.root)
    eval_row = json.loads(Path(config["generation"]["prompts"]).read_text().splitlines()[0])
    Path(config["generation"]["exclude_prompts"][0]).write_text(json.dumps(eval_row) + "\n")
    with pytest.raises(ValueError, match="overlaps excluded training"):
        build_plan(config, inputs.source.parent, inputs.root)


def test_plan_rejects_output_containing_inputs_or_invalid_filename_ids(tiny_inputs):
    inputs = tiny_inputs
    with pytest.raises(ValueError, match="must not contain each other"):
        build_plan(inputs.config, inputs.source.parent, inputs.bank / "nested-run")
    bad = copy.deepcopy(inputs.config)
    bad["feature_sets"][0]["id"] = "../escape"
    with pytest.raises(ValueError, match="invalid experiment ID"):
        build_plan(bad, inputs.source.parent, inputs.root)


def test_real_generation_pipeline_metadata_pairing_seed_aggregation_and_rejections(tiny_inputs, monkeypatch):
    import transformers

    from xrl_analysis.mechanisms import rollout
    from xrl_analysis.mechanisms.__main__ import main as mechanism_main

    class TinyTokenizer:
        eos_token_id = 31
        pad_token_id = 0

        def decode(self, tokens, **kwargs):
            return " ".join(str(token) for token in tokens)

        def get_vocab(self):
            return {str(token): token for token in range(32)}

    def grader(text, _ground_truth):
        # A deterministic endpoint on the actually sampled first token; no MATH
        # verifier download and no mocking model.generate or generated values.
        return float(int(text.split()[0]) % 2 == 0)

    calls = []

    def dispatch(argv, *, shell, cwd, stdout, stderr):
        assert not shell and argv[1] == "-m"
        assert argv[2] in ("xrl_analysis.sae", "xrl_analysis.mechanisms")
        calls.append(list(argv))
        entrypoint = sae_main if argv[2] == "xrl_analysis.sae" else mechanism_main
        with redirect_stdout(stdout):
            code = entrypoint(argv[3:])
        return SimpleNamespace(returncode=code)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: TinyTokenizer())
    monkeypatch.setattr(rollout, "math_verifier", lambda: grader)
    monkeypatch.setattr(runner.subprocess, "run", dispatch)
    inputs = tiny_inputs
    config = generation_config(inputs)
    inputs.source.write_text(json.dumps(config))
    plan = freeze(inputs.source, inputs.root)
    outcome = runner.run(inputs.root)
    assert outcome["complete"] and outcome["executed"] == len(plan["jobs"])
    assert len(calls) == len(plan["jobs"])
    completed = {job["job_id"]: load_result(inputs.root, plan, job) for job in plan["jobs"]}
    generation = [envelope for envelope in completed.values() if envelope["job"]["kind"] == "generation"]
    assert len(generation) == 28
    intact = {(e["job"]["checkpoint"], e["job"]["seed"]): e["result"] for e in generation
              if e["job"]["condition"] == "intact"}
    for envelope in generation:
        job, report = envelope["job"], envelope["result"]
        checkpoint = next(c for c in plan["checkpoints"] if c["id"] == job["checkpoint"])
        assert report["model_fingerprint"] == checkpoint["model_fingerprint"]
        assert report["bank_id"] == plan["bank_id"] and report["split"] == "validation"
        assert report["leakage_audit"] == plan["generation_audit"]
        assert report["features"] == job["features"] and report["feature_scale"] == job["scale"]
        assert report["sampling"]["max_new_tokens"] == 4 and report["sampling"]["max_length"] == 32
        assert report["tokenizer_id"] == "tiny" and report["runtime"]
        for field in ("prompts_sha256", "config_sha256", "tokenizer_vocabulary_hash", "tokenizer_files_hash"):
            assert len(report[field]) == 64
        assert len(report["excluded_prompt_files"]) == 1
        assert "no KV cache" in report["patch_scope"]
        if job["condition"] != "intact":
            assert report["dictionary_id"] == plan["dictionary_id"]
            assert report["dictionary_bank_id"] == plan["bank_id"] and report["hook"] == plan["hook"]
            assert "last prompt token" in report["patch_scope"]
        for row in report["records"]:
            assert row["generated_tokens"] == len(row["response_ids"])
            assert row["ended_with_eos"] == (row["response_ids"][-1] == 31)
            assert row["truncated"] == (len(row["response_ids"]) == 4 and not row["ended_with_eos"])
            assert row["reward"] == grader(row["text"], "0")
            assert row["family_id"] and row["difficulty_initial"]
        if job["condition"] != "intact" and job["scale"] == 1:
            baseline = intact[(job["checkpoint"], job["seed"])]
            paired = lambda result: {(r["sample_id"], r["sample_index"], r["seed"]): (r["response_ids"], r["reward"])
                                     for r in result["records"]}
            assert paired(report) == paired(baseline)

    summary = runner.summarize_run(inputs.root, inputs.root / "summary")
    assert len(summary["generation_effects"]) == 14
    assert summary["bootstrap"]["unit"] == "question"
    for effect in summary["generation_effects"]:
        assert effect["seeds"] == [17, 19]
        jobs = [item for item in summary["job_effects"] if item["kind"] == "generation"
                and item["checkpoint"] == effect["checkpoint"] and item["feature_set"] == effect["feature_set"]
                and item["condition"] == effect["condition"]]
        assert len(jobs) == 2 and effect["effects"]["overall"]["questions"] == 2
        for question in effect["question_records"]:
            for endpoint in ("effect", "baseline", "changed"):
                expected = np.mean([next(r[endpoint] for r in job["question_records"]
                                         if r["sample_id"] == question["sample_id"]) for job in jobs])
                assert question[endpoint] == pytest.approx(expected)
        if effect["scale"] == 1:
            assert effect["effects"]["overall"]["mean"] == 0.

    # Even coordinated omission from every job must fail against the frozen
    # prompt inventory, despite all surviving reports still aligning together.
    missing_question = copy.deepcopy(completed)
    for envelope in missing_question.values():
        if envelope["job"]["kind"] == "generation":
            report = envelope["result"]
            report["records"] = [row for row in report["records"] if row["sample_id"] != "q2"]
            report["questions"] = 1
    for envelope in missing_question.values():
        if envelope["job"]["kind"] == "generation":
            with pytest.raises(ValueError, match="question/sample matrix"):
                runner._validate_output(plan, envelope["job"], envelope["result"], missing_question)
    baseline = next(e for e in generation if e["job"]["condition"] == "intact")
    wrong_audit = copy.deepcopy(baseline["result"])
    wrong_audit["leakage_audit"]["excluded_prompts_hash"] = "wrong-inventory"
    with pytest.raises(ValueError, match="audit differs"):
        runner._validate_output(plan, baseline["job"], wrong_audit, completed)
    wrong_model = copy.deepcopy(baseline["result"])
    wrong_model["model_fingerprint"] = "wrong-checkpoint"
    with pytest.raises(ValueError, match="model fingerprint"):
        runner._validate_output(plan, baseline["job"], wrong_model, completed)
    resumed = runner.run(inputs.root)
    assert resumed["executed"] == 0 and len(calls) == len(plan["jobs"])
