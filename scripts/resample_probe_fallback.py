"""EXP-006 probe64 v2 fallback resample (runbook 2026-09-07 §6.1).

The trainer-side probe rollout silently drops prompts longer than
data.max_prompt_length=1024 tokens (filter_overlong_prompts), so a small number
of probe64 samples have no step0 rollout text in any arm dump. Per the
pre-registered fallback ("若无可用step0文本…在同一base上对该题固定补采32条一次"),
this script resamples n=32 responses for exactly those missing samples from the
base model, scores them with the same verifier chain
(verl.utils.reward_score.math_verify, validated to reproduce 80/80 dump scores
on covered records), and writes records in the probe-dump jsonl schema so the
standard build-bank pass consumes a single merged file.

Determinism contract (pre-registered):
  per-request torch seed = sha256(generation_seed | sample_id | rollout_index)
  generation_seed = 20260909, n = 32, temperature = 1.0, top_p = 1.0,
  top_k disabled (= -1 semantics), max_new_tokens = 3072, one pass only
  (no resampling-until-correct).

The stored `input` string reproduces the dump serialization exactly
(verified 63/63 on covered probe64 samples):
  "system\n{SYS}\nuser\n{user}\nassistant\n" with special tokens stripped;
`output` is decoded with skip_special_tokens=True.

Usage:
  python3 scripts/resample_probe_fallback.py \
    --probe64 /home/admin/analysis/EXP-006/seed42_probe64_v2/data/probe64.parquet \
    --sample-ids /home/admin/analysis/EXP-006/seed42_probe64_v2/data/probe64_sample_ids.txt \
    --reference-dump <EXP-005-math frontier_only probe 0.jsonl> \
    --model /home/admin/models/Qwen2.5-Math-1.5B \
    --output /home/admin/analysis/EXP-006/seed42_probe64_v2/data/resample_fallback.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
GENERATION_SEED = 20260909
N_SAMPLES = 32
MAX_NEW_TOKENS = 3072


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def serialize_prompt(messages: list[dict]) -> str:
    """Dump-faithful plain-text serialization (special tokens stripped)."""
    if not messages or messages[0]["role"] != "system":
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    return "\n".join(m["role"] + "\n" + m["content"] for m in messages) + "\nassistant\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe64", required=True)
    ap.add_argument("--sample-ids", required=True)
    ap.add_argument("--reference-dump", required=True, help="probe 0.jsonl used for schema/serialization checks")
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", type=int, nargs=2, default=None, metavar=("K", "N"),
                    help="shard k of n: only rollout indices with i %% n == k")
    args = ap.parse_args()

    allowlisted = {s.strip() for s in open(args.sample_ids) if s.strip()}
    covered = set()
    ref_record = None
    with open(args.reference_dump) as f:
        for line in f:
            r = json.loads(line)
            if r["sample_id"] in allowlisted:
                covered.add(r["sample_id"])
                if ref_record is None:
                    ref_record = r
    missing = sorted(allowlisted - covered)
    print(f"allowlisted={len(allowlisted)} covered={len(covered)} missing={len(missing)}: {missing}")
    if not missing:
        open(args.output, "w").close()
        return 0

    df = pd.read_parquet(args.probe64)
    df = df[df.sample_id.isin(missing)]
    assert len(df) == len(missing)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(args.device)
    model.eval()
    gen_cfg = json.load(open(f"{args.model}/generation_config.json"))
    eos_ids = sorted({tok.eos_token_id, gen_cfg.get("eos_token_id", tok.eos_token_id)})
    print(f"eos ids: {eos_ids}")

    records = []
    for _, row in df.iterrows():
        sid = row["sample_id"]
        messages = [dict(m) for m in row["prompt"]]
        plain_input = serialize_prompt(messages)
        chat_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # assert the plain-text form equals the chat template minus special markers
        stripped = chat_text
        for st in tok.additional_special_tokens or []:
            stripped = stripped.replace(st, "")
        for st in ("<|im_start|>", "<|im_end|>"):
            stripped = stripped.replace(st, "")
        assert stripped == plain_input, (repr(stripped[:80]), repr(plain_input[:80]))

        ids = tok(chat_text, add_special_tokens=False, return_tensors="pt").input_ids.to(args.device)
        extra = row["extra_info"] if isinstance(row["extra_info"], dict) else {}
        src_index = int(extra.get("index", -1))
        for i in range(N_SAMPLES):
            if args.shard and i % args.shard[1] != args.shard[0]:
                continue
            seed = stable_seed(GENERATION_SEED, sid, i)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            out = model.generate(
                ids,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,  # disabled == top_k=-1 in vllm
                max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
            )
            resp_ids = out[0, ids.shape[1]:]
            output_text = tok.decode(resp_ids, skip_special_tokens=True)
            score = float(row_score(output_text, row["reward_model"]["ground_truth"]))
            records.append({
                "data_source": row["data_source"],
                "difficulty_layer": row["difficulty_layer"],
                "difficulty_success_rate": float(row.get("difficulty_success_rate", float("nan"))),
                "ground_truth": row["reward_model"]["ground_truth"],
                "index": src_index,
                "input": plain_input,
                "output": output_text,
                "probe_seed": GENERATION_SEED,
                "reward": score,
                "rollout_group_index": 0,
                "rollout_index": i,
                "sample_id": sid,
                "score": score,
                "step": 0,
                "trajectory_id": "xrl:trajectory:"
                + hashlib.sha256(f"resample|{GENERATION_SEED}|{sid}|{i}".encode()).hexdigest()[:24],
                "resample_reason": "prompt_overlong_missing_from_step0_dump",
                "resample_seed": seed,
            })
            print(f"  {sid[:28]} r{i:02d} score={score} tokens={len(resp_ids)}")
    with open(args.output, "x") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} records -> {args.output}")
    return 0


def row_score(output_text: str, ground_truth: str) -> float:
    from verl.utils.reward_score import math_verify

    return float(math_verify.compute_score(output_text, ground_truth))


if __name__ == "__main__":
    raise SystemExit(main())
