from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd
import torch

from xrl_analysis.output_dynamics import (
    build_bank_records,
    compare_score_frames,
    d2_readiness,
    freeze_probe_rows,
    linearize_bank_records,
    score_bank_records,
    select_fixed_responses,
    tokenize_fixed_response,
)


class CharacterTokenizer:
    name_or_path = "character-test"
    bos_token_id = None
    eos_token_id = 0
    pad_token_id = 0
    chat_template = None

    def __len__(self):
        return 512

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(char) for char in text]


class ShiftModel(torch.nn.Module):
    def __init__(self, vocab_size=512):
        super().__init__()
        self.vocab_size = vocab_size
        self.scale = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, input_ids, attention_mask, use_cache=False):
        del attention_mask, use_cache
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, self.vocab_size, device=input_ids.device)
        for position in range(length - 1):
            logits[:, position, input_ids[:, position + 1]] = self.scale
        return type("Output", (), {"logits": logits})


def rollout(sample, trajectory, output, score, difficulty="hard"):
    return {
        "sample_id": sample,
        "trajectory_id": trajectory,
        "input": "Question: 1+1?\nAnswer:",
        "output": output,
        "score": score,
        "difficulty_layer": difficulty,
        "data_source": "unit",
        "index": 1,
    }


class OutputDynamicsTest(unittest.TestCase):
    def test_selection_prefers_one_correct_and_one_incorrect(self):
        records = [
            rollout("s1", "t1", " 2", 1),
            rollout("s1", "t2", " 3", 0),
            rollout("s1", "t3", " 4", 0),
        ]
        selected = select_fixed_responses(records, max_per_sample=2)
        self.assertEqual({float(record["score"]) > 0 for record in selected}, {True, False})

    def test_freeze_probe_is_stable_and_balanced(self):
        rows = []
        for layer in ("hard", "frontier-hard", "frontier-easy", "easy"):
            for index in range(3):
                rows.append(
                    {
                        "difficulty_layer": layer,
                        "data_source": "unit",
                        "extra_info": {"index": f"{layer}-{index}"},
                        "prompt": [{"role": "user", "content": f"{layer} {index}"}],
                    }
                )
        # The real data uses numeric indices; use them here as well.
        for index, row in enumerate(rows):
            row["extra_info"]["index"] = index
        selected_a, manifest_a = freeze_probe_rows(
            pd.DataFrame(rows), per_layer=2, selection_seed=7
        )
        selected_b, manifest_b = freeze_probe_rows(
            pd.DataFrame(list(reversed(rows))), per_layer=2, selection_seed=7
        )
        self.assertEqual(set(selected_a["sample_id"]), set(selected_b["sample_id"]))
        self.assertEqual(manifest_a["counts"], {layer: 2 for layer in manifest_a["layers"]})
        self.assertEqual(manifest_a["probe_id"], manifest_b["probe_id"])

    def test_bank_has_frozen_shifted_targets_and_fingerprint(self):
        records, manifest = build_bank_records(
            [rollout("s1", "t1", " 2", 1)], CharacterTokenizer()
        )
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertGreater(record["response_start"], 0)
        self.assertEqual(record["response_content_target_indices"][0], record["response_start"])
        self.assertTrue(all(index >= 1 for index in record["response_content_target_indices"]))
        self.assertEqual(record["bank_id"], manifest["bank_id"])

    def test_empty_prompt_is_rejected_for_causal_shift(self):
        with self.assertRaisesRegex(ValueError, "prompt has no tokens"):
            tokenize_fixed_response(CharacterTokenizer(), "", "answer")

    def test_scorer_uses_logits_at_j_minus_one(self):
        records, _ = build_bank_records(
            [rollout("s1", "t1", " 2", 1)], CharacterTokenizer()
        )
        rows = score_bank_records(
            ShiftModel(), records, checkpoint_id="unit", device=torch.device("cpu")
        )
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0].mean_target_logit, 2.0)
        self.assertEqual(rows[0].target_token_count, 2)

    def test_linearization_is_exact_for_identical_models(self):
        records, _ = build_bank_records(
            [rollout("s1", "t1", " 2", 1)], CharacterTokenizer()
        )
        rows = linearize_bank_records(
            ShiftModel(),
            ShiftModel(),
            records,
            old_checkpoint_id="old",
            new_checkpoint_id="new",
            device=torch.device("cpu"),
        )
        self.assertAlmostEqual(rows[0]["actual_delta_mean_logp"], 0.0)
        self.assertAlmostEqual(rows[0]["predicted_delta_mean_logp"], 0.0)
        self.assertAlmostEqual(rows[0]["linearization_residual"], 0.0)

    def test_compare_checks_bank_and_averages_responses_within_sample(self):
        base = {
            "sample_id": "s1", "difficulty_initial": "hard", "target_token_count": 2,
            "bank_id": "bank", "checkpoint_id": "old", "mean_target_logit": 1.0,
            "mean_logsumexp": 3.0,
        }
        old = [
            {**base, "response_id": "r1", "mean_logp": -2.0},
            {**base, "response_id": "r2", "mean_logp": -3.0},
        ]
        new = [
            {**row, "checkpoint_id": "new", "mean_logp": row["mean_logp"] + delta,
             "mean_target_logit": 1.0 + delta, "mean_logsumexp": 3.0}
            for row, delta in zip(old, (0.2, 0.4))
        ]
        with tempfile.TemporaryDirectory() as directory:
            old_path = Path(directory) / "old.parquet"
            new_path = Path(directory) / "new.parquet"
            pd.DataFrame(old).to_parquet(old_path, index=False)
            pd.DataFrame(new).to_parquet(new_path, index=False)
            intervals, summary = compare_score_frames(old_path, new_path)
        self.assertEqual(len(intervals), 2)
        self.assertAlmostEqual(summary[0]["mean_delta_logp"], 0.3)
        self.assertEqual(summary[0]["sample_count"], 1)

    def test_d2_readiness_never_treats_gradient_norms_as_replay_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            path.write_text('{"gradient_norms": "bucket_metrics.jsonl"}', encoding="utf-8")
            report = d2_readiness(path)
        self.assertFalse(report["ready"])
        self.assertIn("optimizer_state", report["missing"])
        self.assertIn("rollout_groups", report["missing"])


if __name__ == "__main__":
    unittest.main()
