"""Rebuild chapter3 transfer-example inputs on the remote host after the reinstall.

The pre-registered plan (docs/experiments/math/2026-09-23-chapter3-minimal-transfer-example.md
§6.1) expects a frozen five-class groups artifact plus a five-class probe bank. Both
upstream artifacts lived under the reinstalled host's lost /tmp and /home/admin trees,
so this driver rebuilds the four-class variant (hard, frontier-hard, frontier-easy,
easy) decided on 2026-09-23 from real, persisted records only:

- probe families: every distinct sample_id in the EXP-006-math d2probe natural step-1
  rollout dump (base-anchor GRPO first batch) is mapped back to its natural training
  pool row and assigned the audited exact-prompt family fingerprint;
- source prompts: natural-training-pool questions whose class is requested, excluding
  every probe sample_id and probe family, deduplicated per family, prefrozen chat
  template prompt_ids, shortest-first, N candidates per class for mechanisms sample.

No model is loaded and no responses are generated here. The script writes:
    probe_assignments.jsonl  (sample_id, family_id, split) for freeze-bank and
                             chapter3 --probe-families
    prompts_<class>.jsonl    one file per requested difficulty class
    rebuild_manifest.json    input digests, tokenizer contract, candidate audit

 outputs are created atomically and never replaced.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from xrl_analysis.identity import canonical_fingerprint, make_sample_id
from xrl_analysis.output_dynamics import DIFFICULTY_ORDER, _read_jsonl, _write_jsonl_new, _tokenizer_contract
from xrl_analysis.sae.data import digest, write_json

FAMILY_PREFIX = "xrl:family:"


def family_fingerprint(messages):
    return FAMILY_PREFIX + canonical_fingerprint([dict(message) for message in messages], length=24)


def row_identity(row):
    extra = row["extra_info"]
    if not isinstance(extra, dict) or "index" not in extra:
        raise ValueError("natural parquet row lacks extra_info.index")
    prompt = [dict(message) for message in row["prompt"]]
    sample_id = make_sample_id(str(row["data_source"]), int(extra["index"]), prompt=prompt)
    ground_truth = row["reward_model"].get("ground_truth")
    if not isinstance(ground_truth, str) or not ground_truth:
        raise ValueError(f"natural parquet row {sample_id} lacks ground_truth")
    return sample_id, family_fingerprint(prompt), ground_truth, prompt


def parse_requested_classes(value):
    classes = [item.strip() for item in value.split(",")]
    if not classes or any(item not in DIFFICULTY_ORDER for item in classes) or len(set(classes)) != len(classes):
        raise ValueError(f"classes must be unique labels from {DIFFICULTY_ORDER}")
    if classes != [difficulty for difficulty in DIFFICULTY_ORDER if difficulty in set(classes)]:
        raise ValueError("classes must keep the canonical order")
    return classes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--natural", required=True, help="natural training-pool parquet with real difficulty labels")
    parser.add_argument("--dump", required=True, help="base-anchor rollout dump JSONL (probe rebuild source)")
    parser.add_argument("--model", required=True, help="local tokenizer/model directory (anchor contract)")
    parser.add_argument("--classes", required=True, help="comma-separated canonical-order difficulty classes")
    parser.add_argument("--candidates-per-class", type=int, default=3)
    parser.add_argument("--split", default="validation", choices=("validation", "discovery", "confirmation"))
    parser.add_argument("--max-generation-tokens", type=int, default=2048)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--output", required=True, help="new output directory for the frozen inputs")
    args = parser.parse_args(argv)
    classes = parse_requested_classes(args.classes)
    if args.candidates_per_class < 1:
        raise ValueError("candidates-per-class must be positive")

    import pandas as pd
    from transformers import AutoTokenizer

    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"output exists; choose a new directory: {output}")
    natural_path = Path(args.natural).expanduser().resolve()
    dump_path = Path(args.dump).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    contract = _tokenizer_contract(tokenizer)
    tokenizer_id = canonical_fingerprint(contract)

    frame = pd.read_parquet(natural_path)
    pool = {}
    for row in frame.to_dict("records"):
        sample_id, family, ground_truth, prompt = row_identity(row)
        if sample_id in pool:
            raise ValueError(f"duplicate sample identity in natural pool: {sample_id}")
        pool[sample_id] = {"family_id": family, "ground_truth": ground_truth, "prompt": prompt,
                           "difficulty_layer": row["difficulty_layer"]}

    dump_rows = _read_jsonl(dump_path)
    probe_ids = sorted({row["sample_id"] for row in dump_rows})
    missing = [sample_id for sample_id in probe_ids if sample_id not in pool]
    if missing:
        raise ValueError(f"dump sample_ids absent from the natural pool (first={missing[:3]}); wrong pool or dump")
    probe_families = {pool[sample_id]["family_id"] for sample_id in probe_ids}
    probe_classes = {pool[sample_id]["difficulty_layer"] for sample_id in probe_ids}
    uncovered = [difficulty for difficulty in classes if difficulty not in probe_classes]
    if uncovered:
        raise ValueError(f"probe dump does not cover requested classes: {uncovered}")

    output.mkdir(parents=True, exist_ok=False)
    assignments = [{"sample_id": sample_id, "family_id": pool[sample_id]["family_id"], "split": args.split}
                   for sample_id in probe_ids]
    _write_jsonl_new(output / "probe_assignments.jsonl", assignments)

    selection = []
    by_class = {difficulty: [] for difficulty in classes}
    for sample_id, info in pool.items():
        difficulty = info["difficulty_layer"]
        if difficulty not in by_class or sample_id in set(probe_ids) or info["family_id"] in probe_families:
            continue
        chat_text = tokenizer.apply_chat_template(info["prompt"], tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(chat_text, add_special_tokens=False)["input_ids"]
        if len(prompt_ids) + args.max_generation_tokens > args.max_length:
            continue  # deterministic budget exclusion; never truncate
        by_class[difficulty].append((len(prompt_ids), sample_id, info, prompt_ids))

    for difficulty in classes:
        candidates = sorted(by_class[difficulty], key=lambda item: (item[0], item[1]))
        seen_families, distinct = set(), []
        for length, sample_id, info, prompt_ids in candidates:
            if info["family_id"] in seen_families:
                continue
            seen_families.add(info["family_id"])
            distinct.append((length, sample_id, info, prompt_ids))
            if len(distinct) == args.candidates_per_class:
                break
        if not distinct:
            raise ValueError(f"no eligible source candidates for class {difficulty}")
        records = [{"sample_id": sample_id, "family_id": info["family_id"],
                    "difficulty_initial": difficulty, "tokenizer_id": tokenizer_id,
                    "ground_truth": info["ground_truth"], "prompt_ids": list(prompt_ids)}
                   for _, sample_id, info, prompt_ids in distinct]
        _write_jsonl_new(output / f"prompts_{difficulty}.jsonl", records)
        selection.extend({"class": difficulty, "sample_id": sample_id, "family_id": info["family_id"],
                          "prompt_tokens": length} for length, sample_id, info, _ in distinct)

    manifest = {"schema_version": 1, "artifact": "chapter3-rebuilt-four-class-inputs",
                "classes": classes, "candidates_per_class": args.candidates_per_class,
                "split": args.split, "tokenizer": contract, "tokenizer_id": tokenizer_id,
                "natural_pool": {"path": str(natural_path), "sha256": digest(natural_path)},
                "probe_dump": {"path": str(dump_path), "sha256": digest(dump_path)},
                "probe_sample_count": len(probe_ids), "probe_class_counts": {
                    difficulty: sum(1 for sample_id in probe_ids if pool[sample_id]["difficulty_layer"] == difficulty)
                    for difficulty in classes},
                "probe_family_count": len(probe_families),
                "source_candidates": selection,
                "family_rule": "exact canonical prompt fingerprint; near-duplicate audit still pending",
                "ground_truth_source": "natural parquet reward_model.ground_truth"}
    write_json(output / "rebuild_manifest.json", manifest)
    print(f"wrote probe assignments ({len(probe_ids)} samples) and "
          f"{len(selection)} source candidates to {output}")
    for difficulty in classes:
        chosen = [item for item in selection if item["class"] == difficulty]
        print(f"  {difficulty}: {[item['prompt_tokens'] for item in chosen]} prompt tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
