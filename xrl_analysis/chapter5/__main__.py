"""Prepare and execute a frozen Chapter 5 experiment matrix."""
from __future__ import annotations

import argparse
import json


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    controls = commands.add_parser("match-controls", help="freeze frequency/norm controls on discovery data")
    controls.add_argument("--dictionary", required=True)
    controls.add_argument("--cache", required=True)
    controls.add_argument("--features", type=int, nargs="+", required=True)
    controls.add_argument("--count", type=int, default=3)
    controls.add_argument("--seed", type=int, default=42)
    controls.add_argument("--norm-ratio", type=float, default=1.25)
    controls.add_argument("--firing-ratio", type=float, default=1.5)
    controls.add_argument("--segment", default="response")
    controls.add_argument("--split", choices=("discovery", "validation"), default="discovery")
    controls.add_argument("--output", required=True)
    freeze = commands.add_parser("freeze", help="CPU preflight and immutable job matrix; does not launch GPU")
    freeze.add_argument("--config", required=True)
    freeze.add_argument("--output", required=True)
    run = commands.add_parser("run", help="execute pending jobs and verify completed artifacts")
    run.add_argument("--plan", required=True, help="directory created by freeze")
    run.add_argument("--kind", action="append", choices=("calibration", "train", "cache", "fixed", "generation"))
    run.add_argument("--max-jobs", type=int)
    run.add_argument("--retry-failed", action="store_true", help="archive partial raw outputs, then restart that job")
    summary = commands.add_parser("summarize", help="complete paired question-level bootstrap and CSV")
    summary.add_argument("--plan", required=True)
    summary.add_argument("--output", required=True)
    status = commands.add_parser("status", help="list jobs without loading a model")
    status.add_argument("--plan", required=True)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "match-controls":
            from pathlib import Path

            from xrl_analysis.chapter5.controls import select_controls
            from xrl_analysis.sae.data import ActivationCache, write_json
            from xrl_analysis.sae.dictionary import load_dictionary
            if Path(args.output).exists():
                raise FileExistsError(args.output)
            result = select_controls(load_dictionary(args.dictionary), ActivationCache(args.cache), args.features,
                                     count=args.count, seed=args.seed, norm_ratio=args.norm_ratio,
                                     firing_ratio=args.firing_ratio, split=args.split, segment=args.segment)
            write_json(args.output, result)
        elif args.command == "freeze":
            from xrl_analysis.chapter5.plan import freeze
            plan = freeze(args.config, args.output)
            result = {"plan_id": plan["plan_id"], "jobs": len(plan["jobs"]), "output": plan["output_root"]}
        elif args.command == "run":
            from xrl_analysis.chapter5.runner import run
            result = run(args.plan, kinds=args.kind, max_jobs=args.max_jobs, retry_failed=args.retry_failed)
        elif args.command == "summarize":
            from xrl_analysis.chapter5.runner import summarize_run
            summary = summarize_run(args.plan, args.output)
            result = {"plan_id": summary["plan_id"], "output": args.output, "interactions": len(summary["interactions"])}
        else:
            from pathlib import Path

            from xrl_analysis.chapter5.artifacts import load_plan, load_result
            plan = load_plan(args.plan, check_inputs=False)
            jobs = []
            for job in plan["jobs"]:
                found = Path(args.plan, "results", job["job_id"] + ".json").exists()
                if found:
                    load_result(args.plan, plan, job)
                jobs.append({"job_id": job["job_id"], "kind": job["kind"], "complete": found})
            result = {"plan_id": plan["plan_id"], "jobs": jobs}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, KeyError, TypeError, OSError, ImportError, RuntimeError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
