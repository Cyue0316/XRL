"""EXP-006 D2 fleet driver: run update_transfer_decomposition for arm x step
jobs across the local GPUs, 2 jobs per GPU (measured peak ~52GB/job on
H20-3e 140GB).

Idempotent: a job is skipped when its summary_step*.json exists. Failed jobs
are retried once at the end. Logs land in each job's out dir.

Usage:
  python3 scripts/run_utd_fleet.py --root /home/admin/analysis/EXP-006/update_transfer \
      --arms frontier_only easy_only hard_only --steps 1-8 --jobs-per-gpu 2
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT_DEFAULT = "/home/admin/analysis/EXP-006/update_transfer"


def job_done(out_dir: str, step: int) -> bool:
    return os.path.exists(os.path.join(out_dir, f"summary_step{step:02d}.json"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--arms", nargs="+", default=["frontier_only", "easy_only", "hard_only"])
    ap.add_argument("--steps", default="1-8")
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--num-sketches", type=int, default=0)
    ap.add_argument("--only", default=None, help="comma list of arm:step to restrict")
    args = ap.parse_args()

    lo, hi = args.steps.split("-")
    steps = list(range(int(lo), int(hi) + 1))
    only = set(args.only.split(",")) if args.only else None
    jobs = []
    for arm in args.arms:
        for step in steps:
            if only and f"{arm}:{step}" not in only:
                continue
            out_dir = os.path.join(args.root, arm, f"step{step:02d}")
            if job_done(out_dir, step):
                print(f"skip {arm} step{step} (done)", flush=True)
                continue
            jobs.append((arm, step, out_dir))
    print(f"{len(jobs)} jobs to run", flush=True)

    env = dict(os.environ)
    env.setdefault("XRL_BASE_MODEL", "/home/admin/models/Qwen2.5-Math-1.5B")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    gpus = args.gpus.split(",")
    slots = [(g, s) for g in gpus for s in range(args.jobs_per_gpu)]
    running: dict[subprocess.Popen, tuple] = {}
    failures = []

    def launch(slot, job):
        g, s = slot
        arm, step, out_dir = job
        os.makedirs(out_dir, exist_ok=True)
        log = open(os.path.join(out_dir, "run.log"), "w")
        cmd = [sys.executable, "scripts/update_transfer_decomposition.py", "run",
               "--arm", arm, "--step", str(step), "--out-dir", out_dir,
               "--num-sketches", str(args.num_sketches)]
        if step == 1:
            cmd.append("--gate-E")
        e = dict(env)
        e["CUDA_VISIBLE_DEVICES"] = g
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=e)
        print(f"[{time.strftime('%H:%M:%S')}] launch {arm} step{step} on gpu{g}.{s} pid={p.pid}", flush=True)
        running[p] = (slot, job, log)

    pending = list(jobs)
    for slot, job in zip(slots, pending[: len(slots)]):
        launch(slot, job)
    pending = pending[len(slots):]

    while running:
        done_p = None
        for p in list(running):
            if p.poll() is not None:
                done_p = p
                break
        if done_p is None:
            time.sleep(30)
            continue
        slot, job, log = running.pop(done_p)
        log.close()
        arm, step, out_dir = job
        ok = done_p.returncode == 0 and job_done(out_dir, step)
        print(f"[{time.strftime('%H:%M:%S')}] finish {arm} step{step} rc={done_p.returncode} "
              f"{'OK' if ok else 'FAIL'}", flush=True)
        if not ok:
            failures.append(job)
        if pending:
            launch(slot, pending.pop(0))

    # one retry wave
    if failures:
        print(f"retrying {len(failures)} failed jobs", flush=True)
        pending = list(failures)
        failures = []
        for slot, job in zip(slots, pending[: len(slots)]):
            launch(slot, job)
        pending = pending[len(slots):]
        while running:
            done_p = None
            for p in list(running):
                if p.poll() is not None:
                    done_p = p
                    break
            if done_p is None:
                time.sleep(30)
                continue
            slot, job, log = running.pop(done_p)
            log.close()
            arm, step, out_dir = job
            ok = done_p.returncode == 0 and job_done(out_dir, step)
            print(f"[{time.strftime('%H:%M:%S')}] retry finish {arm} step{step} rc={done_p.returncode} "
                  f"{'OK' if ok else 'FAIL'}", flush=True)
            if not ok:
                failures.append(job)
            if pending:
                launch(slot, pending.pop(0))

    print(f"fleet done; permanent failures: {[(a, s) for a, s, _ in failures]}", flush=True)
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
