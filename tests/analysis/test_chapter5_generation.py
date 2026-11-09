"""Held-out generation audits and controlled-restart CLI wiring (CPU only)."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from xrl_analysis.mechanisms import rollout
from xrl_analysis.mechanisms.__main__ import main, parser
from xrl_analysis.mechanisms.rollout import SamplingSpec, audit_evaluation_prompts, evaluate_generation


def prompt(sample="eval", **changes):
    return {"sample_id": sample, "family_id": f"{sample}-family", "tokenizer_id": "tiny",
            "difficulty_initial": "frontier-hard", "prompt_ids": [1, 3], "ground_truth": "yes", **changes}


def bank_row(p, split="confirmation"):
    return {key: value for key, value in p.items() if key not in ("prompt_ids", "ground_truth")} | {
        "bank_id": "bank", "split": split, "input_ids": p["prompt_ids"] + [7, 9], "response_start": len(p["prompt_ids"])}


def test_evaluation_audit_accepts_heldout_bank_members_and_reports_provenance():
    p, train = prompt(), prompt("train", prompt_ids=[2, 4])
    bank = [bank_row(p), bank_row(p), bank_row(train, "fit")]
    audit = audit_evaluation_prompts([p], bank, "confirmation", [train])
    assert audit["status"] == "complete"
    assert audit["bank_id"] == "bank" and audit["questions"] == 1
    assert audit["heldout_membership_checked"] and audit["training_overlap_checked"]
    assert audit["evaluation_prompts_hash"] != audit["excluded_prompts_hash"]


@pytest.mark.parametrize("change", [{"family_id": "wrong"}, {"difficulty_initial": "easy"}, {"prompt_ids": [8, 8]}])
def test_evaluation_audit_rejects_changed_frozen_identity(change):
    p = prompt()
    with pytest.raises(ValueError, match="differs from its frozen bank prompt"):
        audit_evaluation_prompts([p | change], [bank_row(p)], "confirmation")


def test_evaluation_audit_rejects_wrong_split_and_tokenizer():
    p = prompt()
    with pytest.raises(ValueError, match="not in bank split"):
        audit_evaluation_prompts([p], [bank_row(p, "validation")], "confirmation")
    with pytest.raises(ValueError, match="bank/tokenizer"):
        audit_evaluation_prompts([p | {"tokenizer_id": "other"}], [bank_row(p)], "confirmation")
    with pytest.raises(ValueError, match="validation or confirmation"):
        audit_evaluation_prompts([p], [bank_row(p)], "discovery")


@pytest.mark.parametrize("overlap", ["sample_id", "family_id", "prompt_ids"])
def test_evaluation_audit_rejects_each_training_overlap_even_without_bank(overlap):
    p, train = prompt(), prompt("train", prompt_ids=[2, 4])
    train[overlap] = p[overlap]
    for bank in ([], [bank_row(p)]):
        with pytest.raises(ValueError, match="overlaps excluded training"):
            audit_evaluation_prompts([p], bank, "confirmation", [train])


def test_absent_bank_or_exclusion_pool_never_claims_a_complete_audit():
    p = prompt()
    without_bank = audit_evaluation_prompts([p], [], "confirmation", [prompt("train", prompt_ids=[2])])
    assert without_bank["status"] == "incomplete" and not without_bank["heldout_membership_checked"]
    assert without_bank["training_overlap_checked"]
    without_exclusions = audit_evaluation_prompts([p], [bank_row(p)], "confirmation")
    assert without_exclusions["status"] == "incomplete" and not without_exclusions["training_overlap_checked"]


class FakeTokenizer:
    eos_token_id = 9

    def decode(self, tokens, **kwargs):
        return "yes" if tokens[-1] == self.eos_token_id else "no"

    def get_vocab(self):
        return {"yes": 7, "eos": 9}


def test_generation_records_stop_conditions_and_balanced_metric(monkeypatch):
    outputs = iter([[7, 9], [7, 7], [7, 9], [7, 9]])
    monkeypatch.setattr(rollout, "generate_tokens", lambda *a, **k: next(outputs))
    prompts = [prompt(), prompt("eval2", prompt_ids=[1, 4])]
    dictionary = SimpleNamespace(metadata={"bank_id": "bank", "dictionary_id": "dict", "hook": "model.layers.0"})
    report = evaluate_generation(None, prompts, FakeTokenizer(), SamplingSpec(max_new_tokens=2, max_length=8),
                                 lambda text, gold: float(text == gold), seed=4, samples_per_prompt=2,
                                 bank=[bank_row(p) for p in prompts],
                                 excluded_prompts=[prompt("train", prompt_ids=[3, 5])],
                                 dictionary=dictionary, features=[2], feature_scale=.5)
    assert report["mean_sample_success_rate"] == .75
    assert report["dictionary_id"] == "dict" and report["leakage_audit"]["status"] == "complete"
    assert report["sampling"]["max_new_tokens"] == 2
    assert "last prompt token" in report["patch_scope"]
    first, second = report["records"][:2]
    assert first["ended_with_eos"] and not first["truncated"] and first["generated_tokens"] == 2
    assert not second["ended_with_eos"] and second["truncated"]
    assert first["family_id"] == "eval-family" and first["difficulty_initial"] == "frontier-hard"


def test_generation_rejects_mismatched_dictionary_before_sampling(monkeypatch):
    monkeypatch.setattr(rollout, "generate_tokens", lambda *a, **k: pytest.fail("must audit before sampling"))
    p = prompt()
    kwargs = {"seed": 0, "bank": [bank_row(p)], "features": [0]}
    with pytest.raises(ValueError, match="require a dictionary"):
        evaluate_generation(None, [p], FakeTokenizer(), SamplingSpec(), lambda *a: 0, **kwargs)
    dictionary = SimpleNamespace(metadata={"bank_id": "other", "dictionary_id": "dict", "hook": "model.layers.0"})
    with pytest.raises(ValueError, match="dictionary and evaluation bank"):
        evaluate_generation(None, [p], FakeTokenizer(), SamplingSpec(), lambda *a: 0, dictionary=dictionary, **kwargs)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_generation_cli_preserves_optional_bank_compatibility_and_hashes(tmp_path, monkeypatch):
    import transformers

    import xrl_analysis.mechanisms.__main__ as cli
    import xrl_analysis.sae.model_io as model_io

    p, train = prompt(), prompt("train", prompt_ids=[2, 4])
    prompts_path, train_path = tmp_path / "eval.jsonl", tmp_path / "train.jsonl"
    write_jsonl(prompts_path, [p])
    write_jsonl(train_path, [train])
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"sampling": {"max_new_tokens": 2, "max_length": 8}}))
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer_config.json").write_text('{"eos_token":"eos"}')
    monkeypatch.setattr(cli, "load_bank", lambda path: ([bank_row(p)], {}))
    monkeypatch.setattr(model_io, "model_fingerprint", lambda path: "model-hash")
    monkeypatch.setattr(model_io, "local_model", lambda *a, **k: None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(rollout, "math_verifier", lambda: lambda text, gold: float(text == gold))
    monkeypatch.setattr(rollout, "generate_tokens", lambda *a, **k: [7, 9])
    args = ["generate-eval", "--model", "local-model", "--tokenizer", str(tokenizer), "--prompts", str(prompts_path),
            "--config", str(config), "--max-length", "8", "--samples-per-prompt", "1"]
    for name, options in (("legacy", []), ("audited", ["--bank", "frozen-bank", "--exclude-prompts", str(train_path)])):
        output = tmp_path / f"{name}.json"
        assert main(args + options + ["--output", str(output)]) == 0
        report = json.loads(output.read_text())
        assert report["model_fingerprint"] == "model-hash"
        assert report["prompts_sha256"] and report["tokenizer_files_hash"] and report["config_sha256"]
        assert report["runtime"] and report["sampling"]["max_new_tokens"] == 2
        assert report["leakage_audit"]["status"] == ("complete" if name == "audited" else "incomplete")


def run_args():
    return ["run", "--model", "model", "--reference", "reference", "--tokenizer", "tokenizer",
            "--prompts", "prompts", "--bank", "bank", "--dictionary", "dict", "--target", "target",
            "--prompt-id", "train", "--output", "out"]


def test_restart_optimizer_and_continuation_flags_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        parser().parse_args(run_args() + ["--optimizer-state", "old", "--restart-optimizer-state", "anchor"])


@pytest.mark.parametrize("flag, resumes", [("--optimizer-state", True), ("--restart-optimizer-state", False)])
def test_restart_loads_common_optimizer_without_inheriting_run_metadata(tmp_path, monkeypatch, flag, resumes):
    import transformers

    import xrl_analysis.mechanisms.__main__ as cli
    import xrl_analysis.mechanisms.runner as runner
    import xrl_analysis.mechanisms.targets as targets
    import xrl_analysis.mechanisms.updates as updates
    import xrl_analysis.sae.dictionary as dictionaries
    import xrl_analysis.sae.model_io as model_io

    definition = {"target_id": "target", "spec": {"features": [0], "weights": [1.]}}
    metadata = {"model_fingerprint": "model-hash", "run_id": "old-run", "attempted_steps": 4}
    loaded, called = [], []
    model = SimpleNamespace(requires_grad_=lambda *a: None)
    monkeypatch.setattr(cli, "read_json", lambda path: copy.deepcopy(definition) if str(path) == "target" else {})
    monkeypatch.setattr(cli, "load_bank", lambda path: ([], {}))
    monkeypatch.setattr(cli, "_read_jsonl", lambda path: [prompt("train")])
    monkeypatch.setattr(dictionaries, "load_dictionary", lambda *a: None)
    monkeypatch.setattr(model_io, "model_fingerprint", lambda path: "model-hash")
    monkeypatch.setattr(model_io, "local_model", lambda *a, **k: model)
    monkeypatch.setattr(targets, "FeatureTarget", lambda *a: SimpleNamespace(definition=definition))
    monkeypatch.setattr(targets, "parameters", lambda *a: {})
    monkeypatch.setattr(updates.OptimizerSpec, "build", lambda *a: "fresh-optimizer")

    def load(path, optimizer, named, spec):
        loaded.append((path, optimizer))
        return {"metadata": copy.deepcopy(metadata)}

    monkeypatch.setattr(updates, "load_optimizer", load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(rollout, "math_verifier", lambda: lambda *a: 0)
    monkeypatch.setattr(runner, "run_branch", lambda *a, **k: called.append(k))
    args = run_args()
    args[args.index("--output") + 1] = str(tmp_path / "new-branch")
    assert main(args + [flag, "common-state"]) == 0
    assert loaded == [("common-state", "fresh-optimizer")]
    assert called[0]["resume_metadata"] == (metadata if resumes else None)
    metadata["model_fingerprint"] = "different-model"
    with pytest.raises(SystemExit):
        main(args + [flag, "common-state"])
    assert len(called) == 1
