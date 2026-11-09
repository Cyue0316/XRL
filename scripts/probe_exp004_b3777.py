#!/usr/bin/env python3
"""EXP-004-math 诊断 probe:单题(递推数列 b20=2^4181,train idx 3777)能力涌现探查。

背景:该题被 mix@k 标为 intractable(base 模型 T=0.7/top_p=0.8/top_k=20 × 1,024 采样 0 对),
但 b64 run step 111 训练 rollout(T=1.0)中 3/8 答对且推导正确。本脚本在多个 checkpoint 上
对该题采样 n 条,刻画失败/成功模式随训练的演化。

Usage:
    python3 scripts/probe_exp004_b3777.py --model-path PATH --tag base \
        --temperature 1.0 --top-p 1.0 --top-k -1 --n 64 --out-dir probe_b3777/
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

STOP_TOKEN_IDS = [151643, 151645]
GT = "2^{4181}"

PROBLEM = ("Let a sequence $b_1, b_2, \\ldots$ be defined as $b_1 = 1$, $b_2 = 2$, "
           "and $b_{n+1} = b_n b_{n-1}$.  Calculate $b_{20}$")
MESSAGES = [
    {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
    {"role": "user", "content": PROBLEM + " Let's think step by step and output the final answer within \\boxed{}."},
]


def classify(output: str, score: float) -> str:
    if score > 0:
        return "correct"
    boxes = re.findall(r"\\boxed\{(.*?)\}", output, re.S)
    boxed = boxes[-1] if boxes else ""
    if not boxes:
        return "no_boxed_answer"
    if "4181" in boxed:
        return "boxed_4181_but_wrong_form"  # 提到 4181 但形式不符(如 4181 本身或 2*4181)
    if re.fullmatch(r"\d{50,}", re.sub(r"[^0-9]", "", boxed)) and len(re.sub(r"[^0-9]", "", boxed)) >= 50:
        return "decimal_expansion_attempt"   # 试图展开 2^4181 的十进制
    if re.search(r"2\^\{?\d+\}?", boxed):
        return "closed_form_wrong_exponent"  # 闭式但指数错
    if re.search(r"\d{6,}", boxed):
        return "large_number_guess"          # 其他大数猜测
    return "other_wrong"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--tokenizer-path", default=None)
    ap.add_argument("--tag", required=True, help="输出文件名后缀,如 base / step30")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", default="probe_b3777")
    args = ap.parse_args()

    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from math_verify.metric import math_metric
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path or args.model_path)
    ids = tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, tokenize=True)
    print(f"prompt tokens: {len(ids)}")

    verify_func = math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
    )

    llm = LLM(model=args.model_path, dtype="bfloat16", gpu_memory_utilization=0.85,
              max_model_len=4096, enforce_eager=False)
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p,
                        top_k=args.top_k, max_tokens=args.max_tokens,
                        stop_token_ids=STOP_TOKEN_IDS, seed=1234)
    outs = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp)

    rows = []
    n_correct = 0
    for o in outs[0].outputs:
        text = o.text
        try:
            score, _ = verify_func(["\\boxed{" + GT + "}"], [text])
        except Exception:
            score = 0.0
        score = float(score)
        n_correct += int(score > 0)
        boxes = re.findall(r"\\boxed\{(.*?)\}", text, re.S)
        rows.append({
            "score": score,
            "category": classify(text, score),
            "boxed": (boxes[-1][:120] if boxes else None),
            "n_tokens": len(o.token_ids),
            "mentions_4181": "4181" in text,
            "output": text,
        })

    from collections import Counter
    cat = Counter(r["category"] for r in rows)
    summary = {
        "tag": args.tag, "model": args.model_path, "n": args.n,
        "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
        "pass_rate": n_correct / args.n, "n_correct": n_correct,
        "categories": dict(cat),
        "mentions_4181_rate": sum(r["mentions_4181"] for r in rows) / args.n,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (out_dir / f"{args.tag}.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
