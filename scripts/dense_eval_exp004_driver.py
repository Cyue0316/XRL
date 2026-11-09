#!/usr/bin/env python3
"""Driver: dense offline eval over EXP-004-math seed42 step checkpoints.

For each assigned step: merge FSDP shards (verl.model_merger, CPU) → vLLM greedy
eval subprocess (``scripts/eval_math_exp004_ckpt.py``) → bulk-copy jsonl to the
artifact root → delete merged weights. Idempotent: steps whose output jsonl
already has the full 1,557 rows are skipped.

Sharding: ``--worker-id i --num-workers N --gpu g`` assigns steps
``lo+i, lo+i+N, ...`` to this process and pins subprocesses to GPU ``g``.
Merge is CPU/IO only and runs in-process via subprocess call.

Usage (8 GPUs, one driver per GPU):
    for i in $(seq 0 7); do
      python3 scripts/dense_eval_exp004_driver.py \
        --worker-id $i --num-workers 8 --gpu $i \
        > /home/admin/logs/XRL/dense_eval/worker${i}.log 2>&1 &
    done
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

EXPECTED_ROWS = 1557


def parse_steps(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-root",
                    default="/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/math/natural/seeds/seed42/checkpoints")
    ap.add_argument("--out-root",
                    default="/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/EXP-004-math/seeds/seed42/analysis_artifacts/dense_validation")
    ap.add_argument("--id-map-jsonl",
                    default="/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/EXP-004-math/seeds/seed42/analysis_artifacts/rollouts/validation/0.jsonl")
    ap.add_argument("--steps", default="1-58")
    ap.add_argument("--worker-id", type=int, required=True)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--scratch-root", default="/home/admin/dense_eval_scratch")
    args = ap.parse_args()

    repo = Path("/ossfs/workspace/XRL")
    steps = parse_steps(args.steps)
    my_steps = [s for s in steps if (s - steps[0]) % args.num_workers == args.worker_id]
    scratch = Path(args.scratch_root) / f"worker{args.worker_id}"
    scratch.mkdir(parents=True, exist_ok=True)
    out_root = Path(args.out_root)
    log = lambda m: print(f"[worker {args.worker_id} {time.strftime('%H:%M:%S')}] {m}", flush=True)

    log(f"assigned steps: {my_steps}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["VLLM_LOGGING_LEVEL"] = "WARNING"

    for step in my_steps:
        final_jsonl = out_root / f"{step}.jsonl"
        final_summary = out_root / f"{step}.summary.json"
        if jsonl_rows(final_jsonl) == EXPECTED_ROWS and final_summary.exists():
            log(f"step {step}: already done, skip")
            continue
        ckpt_actor = Path(args.ckpt_root) / f"global_step_{step}" / "actor"
        if not ckpt_actor.exists():
            log(f"step {step}: MISSING ckpt {ckpt_actor}, skip")
            continue

        merged = scratch / f"merged_step{step}"
        shutil.rmtree(merged, ignore_errors=True)
        t0 = time.time()
        r = subprocess.run(
            [sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
             "--local_dir", str(ckpt_actor), "--target_dir", str(merged)],
            cwd=repo, capture_output=True, text=True)
        if r.returncode != 0:
            log(f"step {step}: MERGE FAILED\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
            continue
        log(f"step {step}: merged in {time.time()-t0:.0f}s")

        local_jsonl = scratch / f"{step}.jsonl"
        local_summary = scratch / f"{step}.summary.json"
        t0 = time.time()
        r = subprocess.run(
            [sys.executable, "scripts/eval_math_exp004_ckpt.py",
             "--model-path", str(merged),
             "--step", str(step),
             "--id-map-jsonl", args.id_map_jsonl,
             "--out-jsonl", str(local_jsonl),
             "--summary-json", str(local_summary)],
            cwd=repo, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            log(f"step {step}: EVAL FAILED\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
            shutil.rmtree(merged, ignore_errors=True)
            continue
        if jsonl_rows(local_jsonl) != EXPECTED_ROWS:
            log(f"step {step}: BAD ROW COUNT ({jsonl_rows(local_jsonl)}), not publishing")
            shutil.rmtree(merged, ignore_errors=True)
            continue
        # bulk one-shot copies (Alluxio FUSE: no streaming appends)
        out_root.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_jsonl, final_jsonl)
        shutil.copyfile(local_summary, final_summary)
        shutil.rmtree(merged, ignore_errors=True)
        summary = json.loads(local_summary.read_text())
        log(f"step {step}: done in {time.time()-t0:.0f}s, overall pass@1={summary['overall_pass1']:.4f}")

    log("all assigned steps finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
