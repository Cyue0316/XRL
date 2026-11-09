"""Read-only filesystem inventory for EXP-006 preparation (no model loading).

This checks file presence and shard completeness, not model readability, data
isolation, run completion, or eligibility for an experimental gate.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re


ARMS = (
    "easy_only", "natural_size_matched_easy",
    "frontier_only", "natural_size_matched_frontier",
    "hard_only", "natural_size_matched_hard",
)
SHARD = re.compile(r"model_world_size_(\d+)_rank_(\d+)\.pt")


def present(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def inspect_weights(path: Path) -> dict:
    """Recognize complete FSDP shards or HF weights; config alone is not weights."""
    issues = []
    layouts = []
    for folder in (path, path / "actor", path / "huggingface", path / "actor/huggingface"):
        shards = {}
        for file in folder.glob("model_world_size_*_rank_*.pt"):
            match = SHARD.fullmatch(file.name)
            if match:
                world, rank = map(int, match.groups())
                shards.setdefault(world, {})[rank] = file
        for world, files in sorted(shards.items()):
            missing = [rank for rank in range(world) if rank not in files or not present(files[rank])]
            unexpected = [rank for rank in files if rank >= world]
            if world > 0 and not missing and not unexpected:
                layouts.append({"format": "fsdp", "path": str(folder), "world_size": world})
            else:
                issues.append({"path": str(folder), "world_size": world,
                               "missing_or_empty_ranks": missing, "unexpected_ranks": unexpected})
        for name in ("model.safetensors", "pytorch_model.bin"):
            if present(folder / name):
                layouts.append({"format": "hf", "path": str(folder / name)})
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            index = folder / name
            if not present(index):
                continue
            try:
                data = json.loads(index.read_text(encoding="utf-8"))
                mapping = data["weight_map"]
                if not isinstance(mapping, dict) or not mapping:
                    raise ValueError("empty or invalid weight_map")
                files = set(mapping.values())
                if not all(isinstance(file, str) and file for file in files):
                    raise ValueError("invalid shard names")
                missing = sorted(file for file in files if not present(folder / file))
                if missing:
                    issues.append({"path": str(index), "missing_or_empty_shards": missing})
                else:
                    layouts.append({"format": "hf_sharded", "path": str(index), "shards": len(files)})
            except (ValueError, KeyError, TypeError) as exc:
                issues.append({"path": str(index), "invalid_index": str(exc)})
    return {
        "path": str(path), "weights_present": bool(layouts), "layouts": layouts,
        "issues": issues, "model_load_verified": False,
        "optimizer_files": sorted(str(file) for file in path.rglob("optim*.pt") if present(file)),
        "extra_state_files": sorted(str(file) for file in path.rglob("extra_state*.pt") if present(file)),
        "exact_replay_verified": False,
    }


def inspect_step_files(path: Path, expected: list[int] | None = None) -> dict:
    steps, empty = [], []
    for file in path.glob("*.jsonl"):
        if file.stem.isdigit():
            (steps if present(file) else empty).append(int(file.stem))
    return {
        "path": str(path), "nonempty_steps": sorted(steps), "empty_steps": sorted(empty),
        "missing_expected_steps": sorted(set(expected or []) - set(steps)),
        "contents_verified": False,
    }


def inventory(storage: Path, seeds: list[int], steps: list[int], final_step: int,
              base_model: Path | None = None) -> dict:
    data = storage / "dataset/math/EXP-005"
    artifact_root = storage / "ckpt/XRL/EXP-005-math"
    checkpoint_root = storage / "ckpt/XRL/math/exp005a"
    required = [data / name for name in (
        "_data_manifest.json", "_probe_manifest.json", "probe_exclude_index.json", "probe.parquet",
    )] + [data / arm / "train.parquet" for arm in ARMS]
    report = {
        "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "filesystem_inventory_only", "storage_root": str(storage),
        "requested_seeds": seeds, "requested_checkpoint_steps": steps,
        "data_files": [{"path": str(path), "nonempty": present(path)} for path in required],
        "base_model": inspect_weights(base_model or storage / "models/Qwen2.5-Math-1.5B"),
        "runs": [],
        "pending_checks": [
            "load model shards and verify model/tokenizer/config fingerprints",
            "verify run completion and actual optimizer-step count",
            "verify data IDs, near-duplicates, and train/probe isolation",
            "freeze validation/discovery/confirmation split and response token bank",
            "validate rollout contents, groups, masks, and exact replay state",
        ],
    }
    for arm in ARMS:
        for seed in seeds:
            checkpoints = checkpoint_root / arm / f"seeds/seed{seed}/checkpoints"
            artifacts = artifact_root / arm / f"seeds/seed{seed}/analysis_artifacts"
            available = sorted(int(folder.name.removeprefix("global_step_"))
                               for folder in checkpoints.glob("global_step_*")
                               if folder.is_dir() and folder.name.removeprefix("global_step_").isdigit())
            report["runs"].append({
                "arm": arm, "seed": seed, "artifact_path": str(artifacts),
                "checkpoint_directories": available,
                "requested_checkpoints": [inspect_weights(checkpoints / f"global_step_{step}")
                                          for step in steps],
                "train_rollouts": inspect_step_files(artifacts / "rollouts/train", list(range(1, final_step + 1))),
                "validation_rollouts": inspect_step_files(artifacts / "rollouts/validation", [0, final_step]),
                "probe_rollouts": inspect_step_files(artifacts / "rollouts/probe", [0, final_step]),
                "run_completion_verified": False,
            })
    return report


def positive_list(value: str) -> list[int]:
    try:
        values = sorted(set(int(item) for item in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError("expected nonnegative integers")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-root", type=Path, required=True,
                        help="common storage parent containing dataset/, ckpt/, models/")
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--seeds", type=positive_list, default=[42, 43, 44])
    parser.add_argument("--steps", type=positive_list, default=[4, 16, 64, 116],
                        help="nonzero checkpoints to inventory; base is inspected separately")
    parser.add_argument("--final-step", type=int, default=116)
    parser.add_argument("--output", type=Path, required=True, help="new JSON report; existing file is refused")
    args = parser.parse_args(argv)
    if not args.storage_root.is_dir():
        parser.error(f"storage root is unavailable: {args.storage_root}")
    if args.final_step < 1 or any(step < 1 or step > args.final_step for step in args.steps):
        parser.error("checkpoint steps must be between 1 and final-step")
    report = inventory(args.storage_root.resolve(), args.seeds, args.steps, args.final_step, args.base_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except FileExistsError:
        parser.error(f"report already exists: {args.output}")
    missing_data = sum(not item["nonempty"] for item in report["data_files"])
    missing_models = sum(not ckpt["weights_present"] for run in report["runs"]
                         for ckpt in run["requested_checkpoints"])
    print(f"Inventory: {args.output}; runs={len(report['runs'])}, missing data files={missing_data}, "
          f"missing/incomplete requested checkpoints={missing_models}, "
          f"base weights present={report['base_model']['weights_present']}")
    print("File inventory only; model loading, data isolation, run completion and replay remain unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
