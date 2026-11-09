"""python -m xrl_analysis.feature_explanations --help"""
import argparse
import json

from xrl_analysis.feature_explanations.plan import freeze
from xrl_analysis.feature_explanations.report import summarize
from xrl_analysis.feature_explanations.runner import run, status


def main(argv=None):
    parser = argparse.ArgumentParser(description="Frozen SAE context cards, base/checkpoint J-Lens and validation")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("freeze", help="freeze a completed discovery dynamics analysis")
    command.add_argument("--config", required=True)
    command.add_argument("--output", required=True)
    command = commands.add_parser("run", help="execute or verify immutable jobs")
    command.add_argument("--plan", required=True)
    command.add_argument("--workers", type=int, default=1)
    command.add_argument("--worker-index", type=int, default=0)
    command.add_argument("--max-jobs", type=int)
    command = commands.add_parser("status")
    command.add_argument("--plan", required=True)
    command = commands.add_parser("summarize", help="create feature-level HTML and JSON after every job completes")
    command.add_argument("--plan", required=True)
    command.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        plan = freeze(args.config, args.output)
        result = {"plan_id": plan["plan_id"], "jobs": len(plan["jobs"]), "features": plan["features"],
                  "anchors": len(plan["anchors"]), "missing_anchors": plan["missing_anchors"]}
    elif args.command == "run":
        result = run(args.plan, workers=args.workers, worker_index=args.worker_index, max_jobs=args.max_jobs)
    elif args.command == "status":
        result = status(args.plan)
    else:
        result = summarize(args.plan, args.output)
        result = {"report_id": result["report_id"], "features": len(result["features"]), "output": args.output}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
