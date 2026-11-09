"""D2 exact-update snapshot dump for XRL difficulty-attribution studies.

Dumps the post-advantage batch exactly as it enters ``update_actor`` so that an
offline replay can reconstruct the identical optimizer substeps
(``TensorDict.split`` is order-deterministic and ``ppo_epochs == 1`` in the
GRPO configs this targets).

Analysis-only instrumentation: the hook must not change actor parameters, RNG
consumption, or data flow. All tensors are detached and offloaded to CPU; the
dump happens after advantage computation and before ``update_actor``.

The per-step meta JSON records the loss contract (clip ratios, KL settings,
advantage estimator, loss aggregation, mini/micro batching, optimizer and
schedule hyperparameters) required to rebuild the update outside the trainer.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import torch

SCHEMA_VERSION = 1

# Tensor fields consumed by update_policy / needed to rebuild the forward pass.
TENSOR_FIELDS = (
    "responses",
    "input_ids",
    "attention_mask",
    "position_ids",
    "old_log_probs",
    "ref_log_prob",
    "advantages",
    "token_level_scores",
    "token_level_rewards",
    "response_mask",
    "loss_mask",
)

# Stable identifiers and difficulty annotations carried in non_tensor_batch.
NON_TENSOR_FIELDS = (
    "uid",
    "sample_id",
    "rollout_group_index",
    "data_source",
    "difficulty_layer",
    "difficulty_success_rate",
)


def _loss_contract(actor_config: Any, algorithm_config: Any) -> dict[str, Any]:
    """Extract the update-relevant loss contract from the hydra config."""
    optim = actor_config.get("optim", {})
    return {
        "adv_estimator": str(algorithm_config.get("adv_estimator")),
        "norm_adv_by_std_in_grpo": bool(algorithm_config.get("norm_adv_by_std_in_grpo", True)),
        "use_kl_loss": bool(actor_config.get("use_kl_loss", False)),
        "kl_loss_coef": float(actor_config.get("kl_loss_coef", 0.0)),
        "kl_loss_type": str(actor_config.get("kl_loss_type", "")),
        "use_kl_in_reward": bool(algorithm_config.get("use_kl_in_reward", False)),
        "clip_ratio": float(actor_config.get("clip_ratio", 0.0)),
        "clip_ratio_low": float(actor_config.get("clip_ratio_low", 0.0)),
        "clip_ratio_high": float(actor_config.get("clip_ratio_high", 0.0)),
        "clip_ratio_c": float(actor_config.get("clip_ratio_c", 0.0)),
        "loss_agg_mode": str(actor_config.get("loss_agg_mode", "")),
        "ppo_epochs": int(actor_config.get("ppo_epochs", 1)),
        "ppo_mini_batch_size": int(actor_config.get("ppo_mini_batch_size", 0)),
        "ppo_micro_batch_size_per_gpu": int(actor_config.get("ppo_micro_batch_size_per_gpu", 0)),
        "use_dynamic_bsz": bool(actor_config.get("use_dynamic_bsz", False)),
        "grad_clip": float(actor_config.get("grad_clip", 0.0)),
        "optimizer": {
            "name": "torch.optim.AdamW",
            "lr": float(optim.get("lr", 0.0)),
            "weight_decay": float(optim.get("weight_decay", 0.0)),
            "betas": list(optim.get("betas", (0.9, 0.999))),
            "eps": float(optim.get("eps", 1e-8)),
            "lr_warmup_steps": int(optim.get("lr_warmup_steps", -1)),
            "lr_warmup_steps_ratio": float(optim.get("lr_warmup_steps_ratio", 0.0)),
            "warmup_style": str(optim.get("warmup_style", "constant")),
            "min_lr_ratio": float(optim.get("min_lr_ratio", 0.0)),
            "num_cycles": float(optim.get("num_cycles", 0.5)),
        },
    }


def dump_update_snapshot(batch: Any, global_step: int, config: Any, snapshot_dir: str) -> str:
    """Persist the post-advantage update batch for one global step.

    Args:
        batch: The full DataProto exactly as it will enter ``update_actor``.
        global_step: The trainer's current global step (post-increment).
        config: The full trainer config (used for the loss contract).
        snapshot_dir: Output directory; refuses to overwrite an existing step file.

    Returns:
        The path of the written tensor file.
    """
    os.makedirs(snapshot_dir, exist_ok=True)
    tensor_path = os.path.join(snapshot_dir, f"step_{global_step:06d}.pt")
    meta_path = os.path.join(snapshot_dir, f"step_{global_step:06d}.meta.json")
    if os.path.exists(tensor_path) or os.path.exists(meta_path):
        raise FileExistsError(f"snapshot for step {global_step} already exists in {snapshot_dir}")

    tensors = {}
    if batch.batch is not None:
        for field in TENSOR_FIELDS:
            if field in batch.batch:
                value = batch.batch[field]
                tensors[field] = value.detach().to("cpu", copy=True)

    non_tensor = {}
    for field in NON_TENSOR_FIELDS:
        if field in batch.non_tensor_batch:
            arr = np.asarray(batch.non_tensor_batch[field], dtype=object)
            non_tensor[field] = arr.copy()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "global_step": int(global_step),
        "row_count": len(batch),
        "tensors": tensors,
        "non_tensor": non_tensor,
        "meta_info": {k: v for k, v in dict(batch.meta_info).items() if isinstance(v, (int, float, str, bool))},
    }
    torch.save(payload, tensor_path)

    actor_config = config.actor_rollout_ref.actor
    meta = {
        "schema_version": SCHEMA_VERSION,
        "artifact": "update-snapshot",
        "global_step": int(global_step),
        "row_count": len(batch),
        "tensor_file": os.path.basename(tensor_path),
        "tensor_fields": sorted(tensors.keys()),
        "non_tensor_fields": sorted(non_tensor.keys()),
        "train_batch_size": int(config.data.train_batch_size),
        "rollout_n": int(config.actor_rollout_ref.rollout.n),
        "loss_contract": _loss_contract(actor_config, config.algorithm),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return tensor_path


def maybe_dump_update_snapshot(trainer: Any, batch: Any, metrics: dict, snapshot_config: dict) -> None:
    """Hook entry: schedule and dump an update snapshot when enabled."""
    if not bool(snapshot_config.get("enabled", False)):
        return
    every = int(snapshot_config.get("every", 0))
    if every <= 0 or (trainer.global_steps - 1) % every != 0:
        return
    snapshot_dir = snapshot_config.get("dir", None)
    if not snapshot_dir:
        raise ValueError("trainer.xrl_analysis.update_snapshot.dir is required when enabled")
    path = dump_update_snapshot(batch, trainer.global_steps, trainer.config, snapshot_dir)
    metrics["update_snapshot/dumped"] = 1.0
    print(f"[update_snapshot] dumped step {trainer.global_steps} -> {path}")
