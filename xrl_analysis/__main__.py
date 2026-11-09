"""Command line entrypoint for the XRL analysis integration layer."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from xrl_analysis.artifacts import initialize_artifacts
from xrl_analysis.jlens_bridge import fit_from_xrl_rollouts
from xrl_analysis.third_party import PROJECTS, entrypoint_command, get_project, project_environment, project_status


def _doctor(args: argparse.Namespace) -> int:
    statuses = [project_status(project) for project in PROJECTS.values()]
    if args.json:
        print(json.dumps(statuses, ensure_ascii=False, indent=2))
    else:
        for status in statuses:
            source = "ok" if status["source_ready"] else "missing-source"
            runtime = "ok" if status["runtime_ready"] else "missing-deps"
            missing = ",".join(status["missing_dependencies"] + status["missing_paths"]) or "-"
            print(f"{status['name']:<32} source={source:<14} runtime={runtime:<13} missing={missing}")
    return int(args.strict and any(not status["runtime_ready"] for status in statuses))


def _paths(args: argparse.Namespace) -> int:
    spec = get_project(args.project)
    print(spec.root)
    return 0


def _command(args: argparse.Namespace) -> int:
    spec = get_project(args.project)
    forwarded = list(args.arguments)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    command = entrypoint_command(spec, args.entrypoint, forwarded)
    environment = project_environment(spec, base={})
    print(f"PYTHONPATH={shlex.quote(environment['PYTHONPATH'])}")
    print(shlex.join(command))
    return 0


def _run(args: argparse.Namespace) -> int:
    spec = get_project(args.project)
    forwarded = list(args.arguments)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    command = entrypoint_command(spec, args.entrypoint, forwarded)
    completed = subprocess.run(
        command,
        cwd=spec.root,
        env=project_environment(spec),
        check=False,
    )
    return completed.returncode


def _init_artifacts(args: argparse.Namespace) -> int:
    config = {}
    if args.config_json:
        config = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
    layout = initialize_artifacts(
        root=args.root,
        experiment=args.experiment,
        config=config,
        overwrite_manifest=args.overwrite_manifest,
    )
    print(layout.root)
    return 0


def _fit_jlens(args: argparse.Namespace) -> int:
    layers = None
    if args.layers:
        layers = [int(layer) for layer in args.layers.split(",")]
    fields = tuple(field.strip() for field in args.fields.split(",") if field.strip())
    fit_from_xrl_rollouts(
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        rollout_jsonl=args.rollout_jsonl,
        output_path=args.output,
        source_layers=layers,
        fields=fields,
        prompt_limit=args.prompt_limit,
        device_map=args.device_map,
        dtype=args.dtype,
        dim_batch=args.dim_batch,
        max_seq_len=args.max_seq_len,
        skip_first=args.skip_first,
        checkpoint_every=args.checkpoint_every,
        trust_remote_code=args.trust_remote_code,
    )
    print(Path(args.output).expanduser().resolve())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="XRL third-party analysis integration")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    doctor = subparsers.add_parser("doctor", help="check source trees and optional dependencies")
    doctor.add_argument("--json", action="store_true")
    doctor.add_argument("--strict", action="store_true")
    doctor.set_defaults(handler=_doctor)

    paths = subparsers.add_parser("path", help="print a vendored project root")
    paths.add_argument("project")
    paths.set_defaults(handler=_paths)

    command = subparsers.add_parser("command", help="render an isolated third-party command")
    command.add_argument("project")
    command.add_argument("entrypoint")
    command.add_argument("arguments", nargs=argparse.REMAINDER)
    command.set_defaults(handler=_command)

    run = subparsers.add_parser("run", help="execute an isolated third-party entrypoint")
    run.add_argument("project")
    run.add_argument("entrypoint")
    run.add_argument("arguments", nargs=argparse.REMAINDER)
    run.set_defaults(handler=_run)

    init_artifacts = subparsers.add_parser("init-artifacts", help="create the shared artifact layout")
    init_artifacts.add_argument("--root", required=True)
    init_artifacts.add_argument("--experiment", required=True)
    init_artifacts.add_argument("--config-json")
    init_artifacts.add_argument("--overwrite-manifest", action="store_true")
    init_artifacts.set_defaults(handler=_init_artifacts)

    fit_jlens = subparsers.add_parser("fit-jlens", help="fit Jacobian Lens on XRL rollout JSONL")
    fit_jlens.add_argument("--model", required=True)
    fit_jlens.add_argument("--tokenizer")
    fit_jlens.add_argument("--rollout-jsonl", nargs="+", required=True)
    fit_jlens.add_argument("--output", required=True)
    fit_jlens.add_argument("--layers", help="comma-separated source layer indices")
    fit_jlens.add_argument("--fields", default="input,output")
    fit_jlens.add_argument("--prompt-limit", type=int, default=100)
    fit_jlens.add_argument("--device-map", default="auto")
    fit_jlens.add_argument("--dtype", default="bfloat16")
    fit_jlens.add_argument("--dim-batch", type=int, default=8)
    fit_jlens.add_argument("--max-seq-len", type=int, default=128)
    fit_jlens.add_argument("--skip-first", type=int, default=16)
    fit_jlens.add_argument("--checkpoint-every", type=int, default=10)
    fit_jlens.add_argument("--trust-remote-code", action="store_true")
    fit_jlens.set_defaults(handler=_fit_jlens)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (FileExistsError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
