#!/usr/bin/env python3
"""EXP-004-math dense offline eval: one merged checkpoint × 5 MATH test sets (vLLM greedy).

Replicates the training-loop validation 口径 of ``train_scripts/qwen2.5_math_1.5b_math.sh``
(verl ``ppo_trainer`` ``val_kwargs`` defaults):

- decoding: temperature=0, top_p=1.0, top_k=-1, min_p=0.0, n=1 (greedy)
- ``max_prompt_length=1024`` (assert, training used ``truncation='error'``),
  ``max_response_length=3072``
- prompt: ``tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)``
  passed to vLLM as raw token ids (no re-tokenization ambiguity)
- stop: eos 151643 (<|endoftext|>) + 151645 (<|im_end|>) — superset of the training
  rollout stop condition; either turn-end variant halts generation
- scoring: ``verl.utils.reward_score.math_verify.compute_score`` for all 5 data sources
  (same routing as ``default_compute_score``)
- stable IDs: ``sample_id`` recovered from the training-loop validation dump
  (``validation/0.jsonl``) keyed by ``(data_source, extra_info.index)``;
  ``trajectory_id = make_trajectory_id(sample_id, global_step, 0)`` matches
  ``_attach_trajectory_ids`` for ``val_kwargs.n=1``.

Usage
-----
    python3 scripts/eval_math_exp004_ckpt.py \
        --model-path /scratch/merged_step58 --step 58 \
        --id-map-jsonl .../rollouts/validation/0.jsonl \
        --out-jsonl out/58.jsonl --summary-json out/58.summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TEST_FILES = ["math500", "aime2024", "amc", "minervamath", "olympiadbench"]
STOP_TOKEN_IDS = [151643, 151645]  # <|endoftext|>, <|im_end|>
MAX_PROMPT_LEN = 1024
MAX_RESPONSE_LEN = 3072


def load_id_map(path: Path) -> dict[tuple[str, int], str]:
    """(data_source, extra_info.index) -> sample_id from the training-loop dump."""
    m = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            key = (r["data_source"], int(r["index"]))
            if key in m and m[key] != r["sample_id"]:
                raise ValueError(f"id map key collision: {key}")
            m[key] = r["sample_id"]
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True, help="merged HF model dir (or base model)")
    ap.add_argument("--tokenizer-path", default=None, help="defaults to --model-path")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--id-map-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--summary-json", default=None)
    ap.add_argument("--test-data-dir", default="/ossfs/workspace/XRL/datasets")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()

    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from math_verify.metric import math_metric
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    from xrl_analysis.identity import make_trajectory_id

    tokenizer_path = args.tokenizer_path or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    id_map = load_id_map(Path(args.id_map_jsonl))

    # ---- build eval rows in the same file order as data.val_files ----
    # The training-loop val set is the RLHFDataset with filter_overlong_prompts=True:
    # prompts >1024 tokens are dropped (olympiadbench 674→672, total 1,557). The id map
    # (built from the training-loop dump) encodes exactly that filtered set, so rows
    # missing from the map are the filtered ones — skip them to reproduce the口径.
    rows = []
    n_skipped = 0
    for name in TEST_FILES:
        df = pd.read_parquet(Path(args.test_data_dir) / name / "test.parquet")
        for _, r in df.iterrows():
            data_source = str(r["data_source"])
            index = int(r["extra_info"]["index"])
            key = (data_source, index)
            if key not in id_map:
                n_skipped += 1
                continue
            messages = r["prompt"].tolist()
            ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
            if len(ids) > MAX_PROMPT_LEN:
                raise ValueError(f"{name}: prompt exceeds {MAX_PROMPT_LEN} tokens ({len(ids)})")
            rows.append(
                {
                    "prompt_token_ids": ids,
                    "input": tokenizer.decode(ids, skip_special_tokens=True),
                    "data_source": data_source,
                    "index": index,
                    "ground_truth": str(r["reward_model"]["ground_truth"]),
                    "sample_id": id_map[key],
                }
            )
    print(f"loaded {len(rows)} prompts from {len(TEST_FILES)} test sets "
          f"(skipped {n_skipped} overlong-filtered)", flush=True)
    if len(rows) != len(id_map):
        raise ValueError(f"row count {len(rows)} != id map size {len(id_map)}")

    verify_func = math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
    )

    def score_one(output_text: str, ground_truth: str) -> float:
        try:
            ret, _ = verify_func(["\\boxed{" + ground_truth + "}"], [output_text])
            return float(ret)
        except Exception:
            return 0.0

    llm = LLM(
        model=args.model_path,
        tokenizer=tokenizer_path,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=False,
        seed=42,
        disable_log_stats=True,
    )
    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        n=1,
        max_tokens=MAX_RESPONSE_LEN,
        stop_token_ids=STOP_TOKEN_IDS,
        skip_special_tokens=True,
    )
    prompts = [TokensPrompt(prompt_token_ids=r["prompt_token_ids"]) for r in rows]
    outputs = llm.generate(prompts, sp)

    per_source: dict[str, list[float]] = {}
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_tok = 0
    with open(out_path, "w") as f:
        for r, o in zip(rows, outputs):
            text = o.outputs[0].text
            n_tok += len(o.outputs[0].token_ids)
            score = score_one(text, r["ground_truth"])
            per_source.setdefault(r["data_source"], []).append(score)
            rec = {
                "input": r["input"],
                "output": text,
                "score": score,
                "step": args.step,
                "reward": score,
                "index": r["index"],
                "ground_truth": r["ground_truth"],
                "entropys": None,
                "sample_id": r["sample_id"],
                "trajectory_id": make_trajectory_id(r["sample_id"], args.step, 0),
                "rollout_group_index": 0,
                "rollout_index": 0,
                "difficulty": None,
                "data_source": r["data_source"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "step": args.step,
        "n": len(rows),
        "gen_tokens": n_tok,
        "overall_pass1": sum(s for v in per_source.values() for s in v) / len(rows),
        "per_source": {k: {"n": len(v), "pass1": sum(v) / len(v)} for k, v in per_source.items()},
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
