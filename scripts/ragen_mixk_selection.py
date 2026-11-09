#!/usr/bin/env python3
"""Run RAGEN trajectories and apply XRL's Math mix@k difficulty labels."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from xrl_analysis.identity import canonical_fingerprint, make_sample_id


REPO_ROOT = Path(__file__).resolve().parents[1]
DIFFICULTY_PATH = REPO_ROOT / "verl" / "trainer" / "difficulty.py"


def _load_math_difficulty_module():
    """Load the root XRL helper without replacing RAGEN's pinned verl package."""

    spec = importlib.util.spec_from_file_location("xrl_math_difficulty", DIFFICULTY_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load difficulty helpers from {DIFFICULTY_PATH}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves postponed annotations through sys.modules while the
    # module is being executed.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def extract_seed(row: pd.Series, column: str, field: str, fallback: int) -> int:
    value: Any = row[column]
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if hasattr(value, "as_py"):
        value = value.as_py()
    if isinstance(value, dict):
        value = value[field]
    elif field:
        try:
            value = value[field]
        except (KeyError, TypeError, IndexError):
            return int(fallback)
    return int(value)


def extract_successes(rollouts, expected_count: int) -> np.ndarray:
    non_tensor_batch = rollouts.non_tensor_batch or {}
    metrics_list = non_tensor_batch.get("metrics")
    if metrics_list is None:
        raise KeyError("RAGEN rollout output does not contain per-trajectory metrics")

    successes = []
    for trajectory_index, metrics in enumerate(metrics_list):
        if isinstance(metrics, np.ndarray) and metrics.shape == ():
            metrics = metrics.item()
        if not isinstance(metrics, dict):
            raise TypeError(
                f"trajectory {trajectory_index} metrics must be a dict, got {type(metrics)!r}"
            )
        values = [value for key, value in metrics.items() if key.endswith("/success")]
        if len(values) != 1:
            raise ValueError(
                f"trajectory {trajectory_index} expected one */success metric, got {metrics}"
            )
        successes.append(float(values[0]) >= 0.5)

    result = np.asarray(successes, dtype=np.int8)
    if len(result) != expected_count:
        raise ValueError(
            f"expected {expected_count} trajectories for one state, received {len(result)}"
        )
    return result


def extract_shared_initial_state_hash(rollouts, expected_count: int) -> str:
    """Verify group semantics and return a stable hash of the initial state."""

    non_tensor_batch = rollouts.non_tensor_batch or {}
    histories = non_tensor_batch.get("history")
    if histories is None:
        raise KeyError("RAGEN rollout output does not contain trajectory history")
    if len(histories) != expected_count:
        raise ValueError(
            f"expected {expected_count} histories for one state, received {len(histories)}"
        )

    state_hashes = []
    for trajectory_index, history in enumerate(histories):
        if isinstance(history, np.ndarray):
            history = history.item() if history.shape == () else history.tolist()
        if not history or "state" not in history[0]:
            raise ValueError(
                f"trajectory {trajectory_index} does not contain an initial state"
            )
        serialized = json.dumps(
            history[0]["state"], ensure_ascii=False, sort_keys=True, default=repr
        ).encode("utf-8")
        state_hashes.append(hashlib.sha256(serialized).hexdigest())

    unique_hashes = set(state_hashes)
    if len(unique_hashes) != 1:
        raise ValueError(
            "the rollout group does not share one initial state: "
            f"found {len(unique_hashes)} distinct states"
        )
    return state_hashes[0]


def _select_dataset(config) -> tuple[pd.DataFrame, np.ndarray]:
    dataset_path = Path(hydra.utils.to_absolute_path(config.selection.dataset_path))
    dataset = pd.read_parquet(dataset_path)

    expected_source = config.selection.get("expected_data_source")
    if expected_source is not None:
        actual_sources = set(dataset["data_source"].astype(str).unique())
        if actual_sources != {str(expected_source)}:
            raise ValueError(
                f"expected data_source={expected_source!r}, found {sorted(actual_sources)}"
            )

    row_start = int(config.selection.get("row_start", 0))
    row_count = config.selection.get("row_count")
    row_stop = len(dataset) if row_count is None else min(len(dataset), row_start + int(row_count))
    if not 0 <= row_start < row_stop <= len(dataset):
        raise ValueError(
            f"invalid row range [{row_start}, {row_stop}) for dataset with {len(dataset)} rows"
        )

    selected = dataset.iloc[row_start:row_stop].copy().reset_index(drop=True)
    selected.insert(0, "ragen_row_index", np.arange(row_start, row_stop, dtype=np.int64))
    fallback_seeds = np.arange(row_start, row_stop, dtype=np.int64) + int(config.seed.val)
    seeds = np.asarray(
        [
            extract_seed(
                row,
                str(config.selection.seed_column),
                str(config.selection.seed_field),
                int(fallback),
            )
            for (_, row), fallback in zip(selected.iterrows(), fallback_seeds)
        ],
        dtype=np.int64,
    )
    selected["agentic_seed"] = seeds
    return selected, seeds


def _selection_fingerprint(config, seeds: np.ndarray) -> str:
    """Identify every setting whose change would invalidate a resumed run."""

    payload = {
        "model_path": str(config.actor_rollout_ref.model.path),
        "environment": OmegaConf.to_container(config.es_manager.val, resolve=True),
        "agent_proxy": OmegaConf.to_container(config.agent_proxy, resolve=True),
        "rollout": {
            key: OmegaConf.select(config, f"actor_rollout_ref.rollout.{key}")
            for key in (
                "response_length",
                "max_model_len",
                "dtype",
                "tensor_model_parallel_size",
            )
        },
        "val_sampling": OmegaConf.to_container(
            config.actor_rollout_ref.rollout.val_kwargs, resolve=True
        ),
        "dataset_path": str(
            Path(hydra.utils.to_absolute_path(config.selection.dataset_path)).resolve()
        ),
        "row_start": int(config.selection.row_start),
        "row_count": config.selection.row_count,
        "expected_data_source": str(config.selection.expected_data_source),
        "seeds_sha256": hashlib.sha256(seeds.tobytes()).hexdigest(),
    }
    return canonical_fingerprint(payload)


def _environment_fingerprint(config) -> str:
    """Identify the model-visible environment independently of selected rows."""

    payload = {
        "environment": OmegaConf.to_container(config.es_manager.val, resolve=True),
        "agent_proxy": OmegaConf.to_container(config.agent_proxy, resolve=True),
        "model_path": str(config.actor_rollout_ref.model.path),
        "rollout": OmegaConf.to_container(config.actor_rollout_ref.rollout, resolve=True),
    }
    return canonical_fingerprint(payload)


def _load_checkpoint(
    path: Path,
    dataset_size: int,
    n_samples: int,
    expected_seeds: np.ndarray,
    expected_fingerprint: str,
):
    if not path.exists():
        return (
            np.full(dataset_size, -1, dtype=np.int32),
            np.full(dataset_size, "", dtype="<U64"),
            0,
        )

    with np.load(path) as checkpoint:
        correct_counts = checkpoint["correct_counts"]
        initial_state_hashes = checkpoint["initial_state_hashes"]
        next_row = int(checkpoint["next_row"])
        checkpoint_n_samples = int(checkpoint["n_samples"])
        checkpoint_seeds = checkpoint["seeds"]
        checkpoint_fingerprint = str(checkpoint["fingerprint"].item())
    if len(correct_counts) != dataset_size:
        raise ValueError("checkpoint does not match the selected dataset size")
    if len(initial_state_hashes) != dataset_size:
        raise ValueError("checkpoint initial-state hashes do not match the dataset size")
    if checkpoint_n_samples != n_samples:
        raise ValueError("checkpoint n_samples does not match the current configuration")
    if not np.array_equal(checkpoint_seeds, expected_seeds):
        raise ValueError("checkpoint seeds do not match the selected dataset")
    if checkpoint_fingerprint != expected_fingerprint:
        raise ValueError(
            "checkpoint was created with a different model, environment, or sampling setup"
        )
    if not 0 <= next_row <= dataset_size:
        raise ValueError("checkpoint next_row is outside the selected dataset")
    if np.any(correct_counts[:next_row] < 0):
        raise ValueError("checkpoint contains unfinished rows before next_row")
    if np.any(initial_state_hashes[:next_row] == ""):
        raise ValueError("checkpoint is missing initial-state hashes before next_row")
    return correct_counts, initial_state_hashes, next_row


def _save_checkpoint(
    path: Path,
    correct_counts: np.ndarray,
    initial_state_hashes: np.ndarray,
    next_row: int,
    n_samples: int,
    seeds: np.ndarray,
    fingerprint: str,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez(
        temporary,
        correct_counts=correct_counts,
        initial_state_hashes=initial_state_hashes,
        next_row=np.int64(next_row),
        n_samples=np.int64(n_samples),
        seeds=seeds,
        fingerprint=np.asarray(fingerprint),
    )
    os.replace(temporary, path)


def write_mix_artifacts(
    dataset: pd.DataFrame,
    correct_counts: np.ndarray,
    initial_state_hashes: np.ndarray,
    n_samples: int,
    output_path: Path,
    config,
    fingerprint: str,
) -> None:
    difficulty = _load_math_difficulty_module()
    dataset = dataset.copy()
    environment_fingerprint = _environment_fingerprint(config)
    dataset["agentic_env_tag"] = str(config.es_manager.val.env_configs.tags[0])
    dataset["environment_fingerprint"] = environment_fingerprint
    dataset["agentic_initial_state_sha256"] = initial_state_hashes
    dataset["sample_id"] = [
        make_sample_id(
            data_source=str(row.get("data_source", config.selection.expected_data_source)),
            source_index=int(row["ragen_row_index"]),
            prompt={"initial_state_sha256": str(initial_state_hash)},
            environment_fingerprint=environment_fingerprint,
        )
        for (_, row), initial_state_hash in zip(dataset.iterrows(), initial_state_hashes)
    ]
    annotated = difficulty.add_mix_metadata(dataset, correct_counts, n_samples)
    annotated.to_parquet(output_path / "mix_difficulty.parquet", index=False)

    summary = {
        "task": str(config.selection.expected_data_source),
        "total_count": int(len(dataset)),
        "num_rollouts": int(n_samples),
        "success_metric": "environment */success",
        "selection_fingerprint": fingerprint,
        "environment_fingerprint": environment_fingerprint,
        "environment_tag": str(config.es_manager.val.env_configs.tags[0]),
        "buckets": {},
    }
    for label in difficulty.mix_label_order(n_samples):
        bucket = annotated[annotated["mix_label"] == label]
        summary["buckets"][label] = {
            "count": int(len(bucket)),
            "fraction": float(len(bucket) / len(annotated)),
            "mean_raw_success_rate": (
                float(bucket["difficulty_raw_success_rate"].mean()) if len(bucket) else None
            ),
        }
        if len(bucket):
            filename = difficulty.mix_label_to_filename(label)
            bucket.to_parquet(output_path / f"{filename}.parquet", index=False)

    with (output_path / "mix_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


@hydra.main(
    version_base=None,
    config_path="../3rdparty/RAGEN/config",
    config_name="xrl_sokoban_mixk_selection",
)
def main(config) -> None:
    OmegaConf.resolve(config)
    n_samples = int(config.selection.n_samples)
    if n_samples != int(config.es_manager.val.group_size):
        raise ValueError("selection.n_samples must equal es_manager.val.group_size")
    if int(config.es_manager.val.env_groups) != 1:
        raise ValueError("offline mix@k processes exactly one environment group at a time")
    if n_samples < 1:
        raise ValueError("selection.n_samples must be positive")

    output_path = Path(hydra.utils.to_absolute_path(config.selection.output_path))
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path / str(config.selection.checkpoint_name)

    dataset, seeds = _select_dataset(config)
    fingerprint = _selection_fingerprint(config, seeds)
    correct_counts, initial_state_hashes, start_row = _load_checkpoint(
        checkpoint_path,
        len(dataset),
        n_samples,
        seeds,
        fingerprint,
    )
    if start_row:
        print(f"Resuming from checkpoint: {start_row}/{len(dataset)} states completed")

    if start_row < len(dataset):
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(config.system.CUDA_VISIBLE_DEVICES)

        from ragen.llm_agent.agent_proxy import (
            LLMAgentProxy,
            VllmWrapperWg,
            _get_rollout_do_sample,
        )
        from transformers import AutoTokenizer
        from verl import DataProto

        tokenizer = AutoTokenizer.from_pretrained(
            config.actor_rollout_ref.model.path,
            trust_remote_code=bool(
                config.actor_rollout_ref.model.get("trust_remote_code", False)
            ),
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        actor_wg = VllmWrapperWg(config, tokenizer)
        proxy = LLMAgentProxy(config, actor_wg, tokenizer)

        # RAGEN's Bandit offsets every replica by an internal seed. That is
        # useful for online training, but violates Math-style n_samples
        # semantics because it also changes the initial prompt. Keep all
        # replicas on the requested dataset seed in this offline evaluator.
        normalized_envs = 0
        for entry in proxy.val_es_manager.envs:
            if hasattr(entry["env"], "internal_seed"):
                entry["env"].internal_seed = 0
                normalized_envs += 1
        if normalized_envs:
            print(f"Normalized internal seed offsets for {normalized_envs} environments")

        request = DataProto(
            batch=None,
            non_tensor_batch=None,
            meta_info={
                "eos_token_id": tokenizer.eos_token_id,
                "pad_token_id": tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": _get_rollout_do_sample(config),
                "validate": True,
                "compute_collapse": False,
            },
        )

        for row_index in range(start_row, len(dataset)):
            seed = int(seeds[row_index])
            # EnvStateManager.reset() expands this seed to all 1,024 replicas
            # in the single group.
            proxy.val_es_manager.base_seed = seed
            rollouts = proxy.rollout(request, val=True)
            successes = extract_successes(rollouts, n_samples)
            initial_state_hashes[row_index] = extract_shared_initial_state_hash(
                rollouts, n_samples
            )
            correct_counts[row_index] = int(successes.sum())
            _save_checkpoint(
                checkpoint_path,
                correct_counts,
                initial_state_hashes,
                row_index + 1,
                n_samples,
                seeds,
                fingerprint,
            )
            print(
                f"[{row_index + 1}/{len(dataset)}] seed={seed} "
                f"success={correct_counts[row_index]}/{n_samples}"
            )
            del rollouts

    if np.any(correct_counts < 0):
        raise RuntimeError("selection completed with unfinished rows")
    write_mix_artifacts(
        dataset,
        correct_counts,
        initial_state_hashes,
        n_samples,
        output_path,
        config,
        fingerprint,
    )


if __name__ == "__main__":
    main()
