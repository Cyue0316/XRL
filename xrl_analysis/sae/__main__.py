"""CLI for preparing and running fixed-text shared SAE experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from xrl_analysis.output_dynamics import _read_jsonl, _write_jsonl_new
from xrl_analysis.sae.data import ActivationCache, freeze_bank, load_bank, write_json


def json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cache_list(path):
    path = Path(path).resolve()
    names = json_file(path)
    if not isinstance(names, list) or not names or not all(isinstance(x, str) for x in names):
        raise ValueError("cache list must be a non-empty JSON array of paths")
    return [ActivationCache(path.parent / name) for name in names]


def save_evaluation(output, result):
    report, arrays = result
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    with (root / "features.npz").open("xb") as stream:
        np.savez(stream, **arrays)
    report["feature_arrays"] = "features.npz; rows follow cells in report.json"
    write_json(root / "report.json", report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    bank = sub.add_parser("freeze-bank", help="attach explicit split/family assignments to frozen token records")
    bank.add_argument("--records", type=Path, required=True)
    bank.add_argument("--assignments", type=Path, required=True)
    bank.add_argument("--excluded-ids", type=Path, help="one forbidden training/final-eval sample ID per line")
    bank.add_argument("--max-positions", type=int, default=128)
    bank.add_argument("--selection-seed", type=int, default=42)
    bank.add_argument("--output", type=Path, required=True)
    extraction = sub.add_parser("extract", help="read the complete fixed bank through a local HF checkpoint")
    extraction.add_argument("--bank", type=Path, required=True)
    extraction.add_argument("--model", type=Path, required=True)
    extraction.add_argument("--state", type=Path, required=True, help="JSON: state_id, kind, arm, seed, trainer_step")
    extraction.add_argument("--layer", default="middle", help="zero-based layer index or middle")
    extraction.add_argument("--output", type=Path, required=True)
    training = sub.add_parser("train", help="train only from fit split; freeze threshold and global preprocessing")
    training.add_argument("--cache-list", type=Path, required=True)
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--dry-run", action="store_true")
    training.add_argument("--k", type=int)
    training.add_argument("--seed", type=int)
    training.add_argument("--exposures", type=int)
    training.add_argument("--architecture", choices=("matryoshka", "batchtopk"))
    training.add_argument("--base-only", action="store_true", default=None)
    evaluation = sub.add_parser("evaluate", help="EV/NMSE/L0/dead latents and per-feature statistics")
    evaluation.add_argument("--cache", type=Path, required=True)
    evaluation.add_argument("--split", choices=("validation", "discovery", "confirmation"), default="validation")
    comparison = sub.add_parser("compare", help="aligned delta_h, decoded delta_z and residual change")
    comparison.add_argument("--old", type=Path, required=True)
    comparison.add_argument("--new", type=Path, required=True)
    comparison.add_argument("--split", choices=("validation", "discovery", "confirmation"), default="discovery")
    comparison.add_argument("--noise-floor", type=float, default=1e-6)
    intervention = sub.add_parser("intervene", help="fixed-text reconstruction/feature intervention with CE measurement")
    intervention.add_argument("--bank", type=Path, required=True)
    intervention.add_argument("--model", type=Path, required=True)
    intervention.add_argument("--split", choices=("validation", "discovery", "confirmation"), default="validation")
    intervention.add_argument("--mode", choices=("noop", "reconstruct", "feature-scale", "restore"), default="noop")
    intervention.add_argument("--features", type=int, nargs="*", default=[])
    intervention.add_argument("--scale", type=float, default=0.)
    intervention.add_argument("--donor", type=Path)
    for child in (evaluation, comparison, intervention):
        child.add_argument("--dictionary", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
    for child in (extraction, training, evaluation, comparison, intervention):
        child.add_argument("--device", default="cpu")
    for child in (extraction, intervention):
        child.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
        child.add_argument("--max-length", type=int, default=8192)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "freeze-bank":
            excluded = args.excluded_ids.read_text().splitlines() if args.excluded_ids else []
            rows, manifest = freeze_bank(_read_jsonl(args.records), _read_jsonl(args.assignments),
                                         excluded_ids=excluded, max_positions=args.max_positions,
                                         selection_seed=args.selection_seed)
            args.output.mkdir(parents=True, exist_ok=False)
            _write_jsonl_new(args.output / "bank.jsonl", rows)
            write_json(args.output / "manifest.json", manifest)
            print(json.dumps(manifest, indent=2))
        elif args.command == "extract":
            from xrl_analysis.sae.model_io import extract, local_model, model_fingerprint
            rows, _ = load_bank(args.bank)
            state = json_file(args.state)
            state["model_fingerprint"] = model_fingerprint(args.model)
            model = local_model(args.model, args.device, args.dtype)
            print(json.dumps(extract(model, rows, args.output, state, layer=args.layer,
                                     device=args.device, max_length=args.max_length), indent=2))
        elif args.command == "train":
            from xrl_analysis.sae.dictionary import resolve_config, train
            caches, config = cache_list(args.cache_list), json_file(args.config)
            config.update({key: getattr(args, key) for key in ("k", "seed", "exposures", "architecture", "base_only")
                           if getattr(args, key) is not None})
            if args.dry_run:
                from xrl_analysis.sae.data import BalancedStream
                from xrl_analysis.sae.dictionary import select_training_caches
                caches = select_training_caches(caches, config.get("base_only", False))
                BalancedStream(caches)
                print(json.dumps(resolve_config(config, caches[0].manifest["activation_dim"]), indent=2))
            else:
                print(json.dumps(train(caches, config, args.output, args.device), indent=2))
        else:
            from xrl_analysis.sae.dictionary import load_dictionary
            dictionary = load_dictionary(args.dictionary, args.device)
            if args.command == "evaluate":
                from xrl_analysis.sae.evaluation import evaluate
                save_evaluation(args.output, evaluate(dictionary, ActivationCache(args.cache), args.split, args.device))
            elif args.command == "compare":
                from xrl_analysis.sae.evaluation import compare
                save_evaluation(args.output, compare(dictionary, ActivationCache(args.old), ActivationCache(args.new),
                                                     args.split, args.device, args.noise_floor))
            else:
                from xrl_analysis.sae.model_io import intervene, local_model, model_fingerprint
                rows, _ = load_bank(args.bank)
                model = local_model(args.model, args.device, args.dtype)
                report = intervene(model, dictionary, rows, split=args.split, mode=args.mode,
                                    features=args.features, scale=args.scale,
                                    donor=ActivationCache(args.donor) if args.donor else None,
                                    device=args.device, max_length=args.max_length)
                report["model_fingerprint"] = model_fingerprint(args.model)
                write_json(args.output, report)
        return 0
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
