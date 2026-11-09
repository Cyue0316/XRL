from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from xrl_analysis.adapters import RAGENAdapter, SAEReasoningAdapter
from xrl_analysis.artifacts import batch_analysis_metadata, initialize_artifacts
from xrl_analysis.identity import (
    interleaved_rollout_indices,
    make_sample_id,
    make_trajectory_ids,
    make_turn_id,
)
from xrl_analysis.jlens_bridge import load_anchor_prompts
from xrl_analysis.third_party import PROJECTS, get_project, project_environment, project_status


class IdentityTest(unittest.TestCase):
    def test_sample_id_is_deterministic_and_environment_sensitive(self):
        first = make_sample_id("gsm8k", 7, prompt=[{"role": "user", "content": "1+1"}])
        second = make_sample_id("gsm8k", 7, prompt=[{"content": "1+1", "role": "user"}])
        agentic = make_sample_id(
            "gsm8k",
            7,
            prompt=[{"role": "user", "content": "1+1"}],
            environment_fingerprint="env-a",
        )
        self.assertEqual(first, second)
        self.assertNotEqual(first, agentic)

    def test_trajectory_ids_distinguish_repeated_exposures(self):
        sample_ids = ["sample-a"] * 4
        rollout_indices = [0, 1, 0, 1]
        exposure_indices = [0, 0, 1, 1]
        trajectory_ids = make_trajectory_ids(
            sample_ids,
            global_step=3,
            rollout_indices=rollout_indices,
            exposure_indices=exposure_indices,
        )
        self.assertEqual(len(set(trajectory_ids)), 4)
        self.assertNotEqual(make_turn_id(trajectory_ids[0], 0), make_turn_id(trajectory_ids[0], 1))
        self.assertEqual(interleaved_rollout_indices(2, 2), rollout_indices)


class ArtifactTest(unittest.TestCase):
    def test_layout_and_manifest_are_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir) / "exp"
            layout = initialize_artifacts(root, "EXP-smoke", {"seed": 1})
            self.assertTrue(layout.run_manifest.is_file())
            self.assertTrue(layout.one_sample_dir.is_dir())
            manifest = json.loads(layout.run_manifest.read_text(encoding="utf-8"))
            self.assertEqual(manifest["experiment"], "EXP-smoke")
            initialize_artifacts(root, "EXP-smoke", {"seed": 1})
            with self.assertRaises(FileExistsError):
                initialize_artifacts(root, "EXP-smoke", {"seed": 2})

    def test_batch_metadata_selects_analysis_contract(self):
        metadata = batch_analysis_metadata(
            {
                "sample_id": ["a", "b"],
                "trajectory_id": ["ta", "tb"],
                "mix_label": ["hard", "easy"],
                "ignored": [1, 2],
            },
            2,
        )
        self.assertEqual(metadata["mix_label"], ["hard", "easy"])
        self.assertNotIn("ignored", metadata)


class ThirdPartyTest(unittest.TestCase):
    def test_all_registered_sources_exist(self):
        for project in PROJECTS.values():
            with self.subTest(project=project.name):
                self.assertTrue(project_status(project)["source_ready"])

    def test_alias_and_isolated_pythonpath(self):
        project = get_project("sae")
        self.assertEqual(project.name, "sae-reasoning")
        environment = project_environment(project, base={})
        entries = environment["PYTHONPATH"].split(os.pathsep)
        self.assertEqual(Path(entries[0]), project.path("TransformerLens"))

    def test_adapters_build_existing_entrypoints(self):
        sae_plan = SAEReasoningAdapter().train("/tmp/config.yaml")
        self.assertTrue(Path(sae_plan.command[1]).is_file())
        ragen_plan = RAGENAdapter().train("xrl_sokoban_selection")
        self.assertTrue(Path(ragen_plan.command[1]).is_file())
        self.assertEqual(ragen_plan.environment["RAGEN_ROOT"], str(get_project("ragen").root))

    def test_ragen_fingerprint_requires_complete_contract(self):
        with self.assertRaises(ValueError):
            RAGENAdapter.environment_fingerprint({"env_tag": "Sokoban"})


class JacobianLensBridgeTest(unittest.TestCase):
    def test_anchor_loader_deduplicates_and_combines_fields(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            rollout_path = Path(temporary_dir) / "rollouts.jsonl"
            rollout_path.write_text(
                "\n".join(
                    [
                        json.dumps({"input": "question", "output": "answer"}),
                        json.dumps({"input": "question", "output": "answer"}),
                        json.dumps({"input": "other", "output": "result"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            prompts = load_anchor_prompts([rollout_path])
            self.assertEqual(prompts, ["question\nanswer", "other\nresult"])


if __name__ == "__main__":
    unittest.main()
