"""Typed adapters between XRL artifacts and vendored project entrypoints."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.third_party import (
    ProjectSpec,
    entrypoint_command,
    get_project,
    import_project_module,
    project_environment,
)


@dataclass(frozen=True)
class LaunchPlan:
    """A reproducible subprocess launch description."""

    project: ProjectSpec
    command: tuple[str, ...]
    cwd: Path
    environment: Mapping[str, str]

    def run(self, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            list(self.command),
            cwd=self.cwd,
            env=dict(self.environment),
            check=check,
        )


class SubprocessAdapter:
    project_name: str

    def __init__(self) -> None:
        self.project = get_project(self.project_name)

    def launch_plan(self, entrypoint: str, arguments: Sequence[str] = ()) -> LaunchPlan:
        return LaunchPlan(
            project=self.project,
            command=tuple(entrypoint_command(self.project, entrypoint, arguments)),
            cwd=self.project.root,
            environment=project_environment(self.project),
        )


class RAGENAdapter(SubprocessAdapter):
    project_name = "ragen"

    def train(self, config_name: str, overrides: Sequence[str] = ()) -> LaunchPlan:
        arguments = ["--config-name", config_name, *overrides]
        return self.launch_plan("train", arguments)

    @staticmethod
    def environment_fingerprint(config: Mapping[str, Any]) -> str:
        required = {
            "env_tag",
            "env_config",
            "prompt_format",
            "reward_config",
            "max_turn",
            "rollout_sampling",
            "model_revision",
            "dataset_source",
        }
        missing = sorted(required.difference(config))
        if missing:
            raise ValueError(f"RAGEN environment fingerprint is missing fields: {missing}")
        return canonical_fingerprint(dict(config))


class SAEReasoningAdapter(SubprocessAdapter):
    project_name = "sae-reasoning"

    def train(self, config_path: Path | str) -> LaunchPlan:
        return self.launch_plan("train", [str(Path(config_path).expanduser().resolve())])

    def score(self, arguments: Sequence[str]) -> LaunchPlan:
        return self.launch_plan("score", arguments)


class TemporalSAEAdapter(SubprocessAdapter):
    project_name = "temporal-saes"

    def train(self, arguments: Sequence[str]) -> LaunchPlan:
        return self.launch_plan("train", arguments)

    def evaluate(self, arguments: Sequence[str]) -> LaunchPlan:
        return self.launch_plan("evaluate", arguments)


class JacobianLensAdapter:
    project_name = "jacobian-lens"

    def load_module(self):
        return import_project_module(self.project_name, "jlens")

    def fit(self, model, prompts, checkpoint_path: Optional[Path | str] = None, **kwargs):
        jlens = self.load_module()
        lens_model = model if hasattr(model, "layout") else jlens.from_hf(model, kwargs.pop("tokenizer"))
        return jlens.fit(
            lens_model,
            prompts=prompts,
            checkpoint_path=None if checkpoint_path is None else str(checkpoint_path),
            **kwargs,
        )


class MechanisticDataAttributionAdapter(SubprocessAdapter):
    project_name = "mechanistic-data-attribution"

    def influence(self, config_path: Path | str) -> LaunchPlan:
        return self.launch_plan(
            "influence",
            ["--config", str(Path(config_path).expanduser().resolve())],
        )

    @staticmethod
    def validate_rl_bridge_manifest(path: Path | str) -> dict[str, Any]:
        """Validate the contract consumed by the future EKFAC RL objective adapter."""

        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        required = {"objective", "checkpoint", "target", "sample_manifest", "gradient_artifacts"}
        missing = sorted(required.difference(manifest))
        if missing:
            raise ValueError(f"MDA RL bridge manifest is missing fields: {missing}")
        if manifest["objective"] not in {"ppo_actor", "grpo_actor"}:
            raise ValueError("MDA RL bridge objective must be ppo_actor or grpo_actor")
        return manifest


ADAPTERS = {
    "ragen": RAGENAdapter,
    "sae-reasoning": SAEReasoningAdapter,
    "temporal-saes": TemporalSAEAdapter,
    "jacobian-lens": JacobianLensAdapter,
    "mechanistic-data-attribution": MechanisticDataAttributionAdapter,
}
