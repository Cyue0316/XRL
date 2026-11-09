from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from xrl_analysis.audit_assets import inspect_step_files, inspect_weights, inventory


class AssetInventoryTest(unittest.TestCase):
    def test_config_only_is_not_a_loadable_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text("{}")
            self.assertFalse(inspect_weights(path)["weights_present"])

    def test_fsdp_requires_every_nonempty_rank_and_never_claims_load_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            actor = path / "actor"
            actor.mkdir()
            (actor / "model_world_size_2_rank_0.pt").write_bytes(b"placeholder")
            self.assertFalse(inspect_weights(path)["weights_present"])
            (actor / "model_world_size_2_rank_1.pt").touch()
            self.assertFalse(inspect_weights(path)["weights_present"])
            (actor / "model_world_size_2_rank_1.pt").write_bytes(b"placeholder")
            result = inspect_weights(path)
            self.assertTrue(result["weights_present"])
            self.assertFalse(result["model_load_verified"])
            self.assertFalse(result["exact_replay_verified"])

    def test_hf_index_does_not_hide_missing_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"a": "part-1.safetensors", "b": "part-2.safetensors"},
            }))
            (path / "part-1.safetensors").write_bytes(b"placeholder")
            self.assertFalse(inspect_weights(path)["weights_present"])
            (path / "part-2.safetensors").write_bytes(b"placeholder")
            self.assertTrue(inspect_weights(path)["weights_present"])

    def test_steps_are_numeric_and_empty_files_are_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for step in [10, 2, 1]:
                (path / f"{step}.jsonl").write_text("{}\n")
            (path / "3.jsonl").touch()
            result = inspect_step_files(path, [1, 2, 3, 4, 10])
            self.assertEqual(result["nonempty_steps"], [1, 2, 10])
            self.assertEqual(result["missing_expected_steps"], [3, 4])
            self.assertFalse(result["contents_verified"])

    def test_absent_runs_are_listed_rather_than_silently_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            report = inventory(Path(directory), [42, 43], [4, 16], 16)
            self.assertEqual(len(report["runs"]), 12)
            self.assertTrue(all(not checkpoint["weights_present"]
                                for run in report["runs"] for checkpoint in run["requested_checkpoints"]))
            self.assertFalse(report["base_model"]["weights_present"])
            self.assertEqual(report["runs"][0]["train_rollouts"]["missing_expected_steps"], list(range(1, 17)))


if __name__ == "__main__":
    unittest.main()
