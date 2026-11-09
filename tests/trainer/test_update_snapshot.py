"""Tests for the D2 update-snapshot dump hook (verl.trainer.ppo.update_snapshot)."""

import json
import os

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.protocol import DataProto
from verl.trainer.ppo.update_snapshot import dump_update_snapshot, maybe_dump_update_snapshot


def _make_batch(rows: int = 6, prompt_len: int = 5, resp_len: int = 7) -> DataProto:
    seq_len = prompt_len + resp_len
    batch = TensorDict(
        {
            "input_ids": torch.arange(rows * seq_len, dtype=torch.long).reshape(rows, seq_len),
            "attention_mask": torch.ones(rows, seq_len, dtype=torch.long),
            "position_ids": torch.arange(seq_len, dtype=torch.long).repeat(rows, 1),
            "responses": torch.arange(rows * resp_len, dtype=torch.long).reshape(rows, resp_len),
            "old_log_probs": torch.full((rows, resp_len), -1.5),
            "ref_log_prob": torch.full((rows, resp_len), -1.6),
            "advantages": torch.randn(rows, resp_len),
            "token_level_scores": torch.zeros(rows, resp_len),
            "response_mask": torch.ones(rows, resp_len, dtype=torch.long),
        },
        batch_size=[rows],
    )
    non_tensor = {
        "uid": np.array([f"u{i}" for i in range(rows)], dtype=object),
        "sample_id": np.array([f"s{i % 3}" for i in range(rows)], dtype=object),
        "rollout_group_index": np.arange(rows) // 2,
    }
    return DataProto(batch=batch, non_tensor_batch=non_tensor, meta_info={"temperature": 1.0})


def _make_config() -> OmegaConf:
    return OmegaConf.create(
        {
            "data": {"train_batch_size": 64},
            "actor_rollout_ref": {
                "rollout": {"n": 8},
                "actor": {
                    "use_kl_loss": True,
                    "kl_loss_coef": 0.001,
                    "kl_loss_type": "low_var_kl",
                    "clip_ratio": 0.2,
                    "clip_ratio_low": 0.2,
                    "clip_ratio_high": 0.2,
                    "clip_ratio_c": 3.0,
                    "loss_agg_mode": "token-mean",
                    "ppo_epochs": 1,
                    "ppo_mini_batch_size": 32,
                    "ppo_micro_batch_size_per_gpu": 4,
                    "use_dynamic_bsz": False,
                    "grad_clip": 1.0,
                    "optim": {"lr": 1e-6, "weight_decay": 0.01},
                },
            },
            "algorithm": {
                "adv_estimator": "grpo",
                "norm_adv_by_std_in_grpo": True,
                "use_kl_in_reward": False,
            },
        }
    )


def test_dump_roundtrip(tmp_path):
    batch = _make_batch()
    config = _make_config()
    path = dump_update_snapshot(batch, global_step=3, config=config, snapshot_dir=str(tmp_path))
    assert os.path.basename(path) == "step_000003.pt"

    payload = torch.load(path, weights_only=False)
    assert payload["schema_version"] == 1
    assert payload["global_step"] == 3
    assert payload["row_count"] == 6
    for field in ("old_log_probs", "ref_log_prob", "advantages", "responses", "input_ids"):
        assert field in payload["tensors"], field
    # tensors are detached CPU copies
    assert not payload["tensors"]["advantages"].requires_grad
    assert payload["tensors"]["advantages"].device.type == "cpu"
    torch.testing.assert_close(payload["tensors"]["old_log_probs"], batch.batch["old_log_probs"])
    assert list(payload["non_tensor"]["sample_id"]) == [f"s{i % 3}" for i in range(6)]

    meta = json.loads((tmp_path / "step_000003.meta.json").read_text())
    assert meta["artifact"] == "update-snapshot"
    contract = meta["loss_contract"]
    assert contract["adv_estimator"] == "grpo"
    assert contract["kl_loss_coef"] == pytest.approx(0.001)
    assert contract["clip_ratio"] == pytest.approx(0.2)
    assert contract["loss_agg_mode"] == "token-mean"
    assert contract["ppo_mini_batch_size"] == 32
    assert contract["optimizer"]["lr"] == pytest.approx(1e-6)
    assert meta["train_batch_size"] == 64
    assert meta["rollout_n"] == 8


def test_dump_refuses_overwrite(tmp_path):
    batch = _make_batch()
    config = _make_config()
    dump_update_snapshot(batch, global_step=1, config=config, snapshot_dir=str(tmp_path))
    with pytest.raises(FileExistsError):
        dump_update_snapshot(batch, global_step=1, config=config, snapshot_dir=str(tmp_path))


def test_hook_gating(tmp_path):
    batch = _make_batch()
    config = _make_config()

    class FakeTrainer:
        pass

    trainer = FakeTrainer()
    trainer.config = config

    metrics = {}
    trainer.global_steps = 1
    maybe_dump_update_snapshot(trainer, batch, metrics, {"enabled": False, "every": 1, "dir": str(tmp_path)})
    assert not (tmp_path / "step_000001.pt").exists()

    trainer.global_steps = 2
    maybe_dump_update_snapshot(trainer, batch, metrics, {"enabled": True, "every": 2, "dir": str(tmp_path)})
    assert not (tmp_path / "step_000002.pt").exists()  # (global_steps-1) % every != 0

    trainer.global_steps = 3
    maybe_dump_update_snapshot(trainer, batch, metrics, {"enabled": True, "every": 2, "dir": str(tmp_path)})
    assert (tmp_path / "step_000003.pt").exists()
    assert metrics["update_snapshot/dumped"] == 1.0

    with pytest.raises(ValueError):
        maybe_dump_update_snapshot(trainer, batch, metrics, {"enabled": True, "every": 1, "dir": None})
