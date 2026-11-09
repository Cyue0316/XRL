"""Chapter 4.2–4.3: all-checkpoint inventory, feature readouts, statistics and figures."""
from __future__ import annotations

import argparse
import json


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="discover ALL cached times and freeze the analysis plan")
    freeze.add_argument("--config", required=True)
    freeze.add_argument("--output", required=True)
    run = commands.add_parser("run", help="reuse activations or prepare missing ones, then encode per question")
    run.add_argument("--plan", required=True)
    run.add_argument("--device")
    run.add_argument("--max-states", type=int)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--worker-index", type=int, default=0)
    summary = commands.add_parser("summarize", help="paired contrasts and all observed feature trajectories")
    summary.add_argument("--plan", required=True)
    summary.add_argument("--output", required=True)
    plot = commands.add_parser("plot", help="render figures in the paper reference style")
    plot.add_argument("--report", required=True)
    plot.add_argument("--output", required=True)
    status = commands.add_parser("status", help="inspect coverage and readout completion markers")
    status.add_argument("--plan", required=True)
    return parser


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "freeze":
            from xrl_analysis.feature_dynamics.pipeline import freeze
            plan = freeze(args.config, args.output)
            result = {"plan_id": plan["plan_id"], "states": len(plan["states"]), "comparisons": len(plan["comparisons"]),
                      "output": args.output, "pairing_gaps": plan["pairing_gaps"]}
        elif args.command == "run":
            from xrl_analysis.feature_dynamics.pipeline import run
            result = run(args.plan, device=args.device, max_states=args.max_states, workers=args.workers, worker_index=args.worker_index)
        elif args.command == "summarize":
            from xrl_analysis.feature_dynamics.pipeline import summarize
            report = summarize(args.plan, args.output)
            result = {"plan_id": report["plan_id"], "output": args.output, "features": report["selection"]["features"]}
        elif args.command == "plot":
            from xrl_analysis.feature_dynamics.plotting import render_report
            result = render_report(args.report, args.output)
        else:
            from xrl_analysis.feature_dynamics.pipeline import status
            result = status(args.plan)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, KeyError, TypeError, OSError, ImportError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
