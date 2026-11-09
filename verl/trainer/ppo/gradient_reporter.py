"""Analysis-only PPO/GRPO gradient decomposition for XRL difficulty studies.

This module adapts RAGEN's gradient reporter to the root Math trainer.  Every
analysis pass sets ``skip_optimizer_step`` and therefore must not change actor
parameters or the learning-rate schedule.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from verl.utils.metric import reduce_metrics
from xrl_analysis.artifacts import write_jsonl


def _bucket_values(batch, field: str) -> np.ndarray:
    if field in batch.non_tensor_batch:
        return np.asarray(batch.non_tensor_batch[field])
    if batch.batch is not None and field in batch.batch:
        return batch.batch[field].detach().cpu().numpy()
    available = sorted(set(batch.non_tensor_batch).union(batch.batch.keys() if batch.batch is not None else ()))
    raise KeyError(f"gradient bucket field {field!r} is missing; available fields: {available}")


def _ordered_labels(values: np.ndarray, configured: Optional[Iterable[Any]]) -> list[Any]:
    if configured:
        return list(configured)
    unique = {value.item() if hasattr(value, "item") else value for value in values}
    return sorted(unique, key=str)


def _metric_bucket_name(label: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", str(label)).strip("_") or "empty"


def _select_bucket(batch, values: np.ndarray, label: Any):
    indices = np.flatnonzero(values == label)
    return batch.select_idxs(indices), len(indices)


def _prepare_analysis_batch(batch, world_size: int, min_bucket_size: int):
    count = len(batch)
    if count < max(world_size, min_bucket_size):
        return None, count
    usable = count - count % world_size
    if usable < min_bucket_size or usable == 0:
        return None, count
    batch = batch.select_idxs(np.arange(usable, dtype=np.int64))
    batch.meta_info = dict(batch.meta_info)
    batch.meta_info["skip_optimizer_step"] = True
    batch.meta_info["grad_component_analysis"] = True
    if batch.batch is not None and "attention_mask" in batch.batch:
        batch.meta_info["global_token_num"] = batch.batch["attention_mask"].sum(dim=-1).tolist()
    return batch, count


def run_gradient_analysis(trainer, batch, metrics: dict[str, Any], config) -> list[dict[str, Any]]:
    """Run full-batch and difficulty-bucket component-gradient passes."""

    field = str(config.get("bucket_field", "difficulty"))
    values = _bucket_values(batch, field)
    labels = _ordered_labels(values, config.get("buckets"))
    include_all = bool(config.get("include_all", True))
    min_bucket_size = int(config.get("min_bucket_size", 1))
    world_size = int(trainer.actor_rollout_wg.world_size)
    candidates = [("all", batch, len(batch))] if include_all else []
    candidates.extend(
        (label, *_select_bucket(batch, values, label))
        for label in labels
    )

    records = []
    for label, candidate, original_count in candidates:
        analysis_batch, untrimmed_count = _prepare_analysis_batch(candidate, world_size, min_bucket_size)
        bucket_name = _metric_bucket_name(label)
        prefix = f"xrl/gradient/{field}={bucket_name}"
        metrics[f"{prefix}/sample_count_untrimmed"] = float(untrimmed_count)
        if analysis_batch is None:
            metrics[f"{prefix}/skipped"] = 1.0
            records.append(
                {
                    "global_step": int(trainer.global_steps),
                    "bucket_field": field,
                    "bucket": label,
                    "sample_count": int(original_count),
                    "usable_sample_count": 0,
                    "skipped": True,
                }
            )
            continue

        actor_output = trainer.actor_rollout_wg.update_actor(analysis_batch)
        actor_metrics = reduce_metrics(actor_output.meta_info["metrics"])
        token_count = None
        if analysis_batch.batch is not None and "response_mask" in analysis_batch.batch:
            token_count = int(analysis_batch.batch["response_mask"].sum().item())
        record = {
            "global_step": int(trainer.global_steps),
            "bucket_field": field,
            "bucket": label,
            "sample_count": int(original_count),
            "usable_sample_count": int(len(analysis_batch)),
            "response_token_count": token_count,
            "skipped": False,
            "actor_metrics": actor_metrics,
        }
        records.append(record)
        metrics[f"{prefix}/sample_count"] = float(len(analysis_batch))
        if token_count is not None:
            metrics[f"{prefix}/response_token_count"] = float(token_count)
        for key, value in actor_metrics.items():
            if key.startswith("actor/grad_norm/") or key.startswith("actor/loss/"):
                suffix = key.split("actor/", 1)[1]
                metrics[f"{prefix}/{suffix}"] = value
                if key.startswith("actor/grad_norm/"):
                    if len(analysis_batch):
                        metrics[f"{prefix}/per_sample/{suffix}"] = value / len(analysis_batch)
                    if token_count:
                        metrics[f"{prefix}/per_token/{suffix}"] = value / token_count

    artifact_dir = config.get("artifact_dir")
    if artifact_dir:
        destination = Path(str(artifact_dir)).expanduser() / "gradients" / f"step={trainer.global_steps}" / "bucket_metrics.jsonl"
        write_jsonl(destination, records)
    return records
