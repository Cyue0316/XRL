"""Registry and isolated launch support for vendored analysis projects."""

from __future__ import annotations

import importlib
import importlib.util
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProjectSpec:
    """Static integration contract for one vendored project."""

    name: str
    relative_root: str
    purpose: str
    required_paths: tuple[str, ...]
    python_paths: tuple[str, ...]
    entrypoints: Mapping[str, str]
    dependencies: tuple[str, ...] = ()
    subprocess_only: bool = True

    @property
    def root(self) -> Path:
        return REPO_ROOT / self.relative_root

    def path(self, relative: str = ".") -> Path:
        return (self.root / relative).resolve()

    def entrypoint(self, name: str) -> Path:
        try:
            relative = self.entrypoints[name]
        except KeyError as exc:
            choices = ", ".join(sorted(self.entrypoints)) or "<none>"
            raise KeyError(f"Unknown {self.name} entrypoint {name!r}; choose {choices}") from exc
        return self.path(relative)

    def resolved_python_paths(self) -> tuple[Path, ...]:
        return tuple(self.path(relative) for relative in self.python_paths)


PROJECTS: dict[str, ProjectSpec] = {
    "ragen": ProjectSpec(
        name="ragen",
        relative_root="3rdparty/RAGEN",
        purpose="multi-turn agent RL environments, training, filtering, and diagnostics",
        required_paths=(
            "README.md",
            "train.py",
            "config/xrl_sokoban_selection.yaml",
            "config/xrl_sokoban_mixk_selection.yaml",
            "ragen",
            "verl",
        ),
        python_paths=("verl", "."),
        entrypoints={"train": "train.py"},
        dependencies=("hydra", "omegaconf", "ray", "torch"),
    ),
    "sae-reasoning": ProjectSpec(
        name="sae-reasoning",
        relative_root="3rdparty/SAE-Reasoning",
        purpose="standard SAE training, reasoning feature scoring, dashboards, and intervention",
        required_paths=("README.md", "training/train_sae.py", "extraction/compute_score.py", "TransformerLens"),
        python_paths=("TransformerLens", "."),
        entrypoints={
            "train": "training/train_sae.py",
            "score": "extraction/compute_score.py",
            "dashboard": "extraction/compute_dashboard.py",
        },
        dependencies=("datasets", "fire", "sae_lens", "torch", "yaml"),
    ),
    "temporal-saes": ProjectSpec(
        name="temporal-saes",
        relative_root="3rdparty/temporal-saes",
        purpose="sequence-aware SAE training and temporal feature evaluation",
        required_paths=(
            "README.md",
            "dictionary_learning/dictionary_learning/train_temporal.py",
            "dictionary_learning/dictionary_learning/eval_temporal.py",
        ),
        python_paths=("dictionary_learning", "."),
        entrypoints={
            "train": "dictionary_learning/dictionary_learning/train_temporal.py",
            "evaluate": "dictionary_learning/dictionary_learning/eval_temporal.py",
        },
        dependencies=("datasets", "nnsight", "torch"),
    ),
    "jacobian-lens": ProjectSpec(
        name="jacobian-lens",
        relative_root="3rdparty/jacobian-lens",
        purpose="Jacobian transport from residual activations to vocabulary readouts",
        required_paths=("README.md", "jlens/__init__.py", "jlens/fitting.py", "jlens/lens.py"),
        python_paths=(".",),
        entrypoints={},
        dependencies=("torch", "transformers"),
        subprocess_only=False,
    ),
    "mechanistic-data-attribution": ProjectSpec(
        name="mechanistic-data-attribution",
        relative_root="3rdparty/Mechanistic-Data-Attribution",
        purpose="EKFAC-based attribution from interpretable units back to training samples",
        required_paths=("README.md", "scripts/run_influence.py", "core", "probes", "libs"),
        python_paths=("libs", "."),
        entrypoints={"influence": "scripts/run_influence.py"},
        dependencies=("numpy", "torch", "transformers", "yaml"),
    ),
}

ALIASES = {
    "mda": "mechanistic-data-attribution",
    "sae": "sae-reasoning",
    "tsae": "temporal-saes",
    "jlens": "jacobian-lens",
}


def get_project(name: str) -> ProjectSpec:
    canonical_name = ALIASES.get(name, name)
    try:
        return PROJECTS[canonical_name]
    except KeyError as exc:
        choices = ", ".join(sorted(PROJECTS))
        raise KeyError(f"Unknown third-party project {name!r}; choose {choices}") from exc


def _dependency_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def project_status(project: ProjectSpec | str) -> dict[str, Any]:
    """Return a side-effect-free health report for a vendored project."""

    spec = get_project(project) if isinstance(project, str) else project
    missing_paths = [relative for relative in spec.required_paths if not spec.path(relative).exists()]
    missing_dependencies = [name for name in spec.dependencies if not _dependency_available(name)]
    return {
        "name": spec.name,
        "root": str(spec.root),
        "purpose": spec.purpose,
        "source_ready": not missing_paths,
        "runtime_ready": not missing_paths and not missing_dependencies,
        "missing_paths": missing_paths,
        "missing_dependencies": missing_dependencies,
        "entrypoints": {name: str(spec.entrypoint(name)) for name in spec.entrypoints},
        "subprocess_only": spec.subprocess_only,
    }


def project_environment(project: ProjectSpec | str, base: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Build an isolated environment without changing the current process."""

    spec = get_project(project) if isinstance(project, str) else project
    environment = dict(os.environ if base is None else base)
    python_paths = [str(path) for path in spec.resolved_python_paths()]
    python_paths.append(str(REPO_ROOT))
    existing = environment.get("PYTHONPATH")
    if existing:
        python_paths.append(existing)
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)
    environment["XRL_REPO_ROOT"] = str(REPO_ROOT)
    environment["XRL_THIRDPARTY_PROJECT"] = spec.name
    if spec.name == "ragen":
        environment["RAGEN_ROOT"] = str(spec.root)
    return environment


def entrypoint_command(
    project: ProjectSpec | str,
    entrypoint: str,
    arguments: Sequence[str] = (),
    python_executable: Optional[str] = None,
) -> list[str]:
    """Build a Python command for an isolated vendored entrypoint."""

    import sys

    spec = get_project(project) if isinstance(project, str) else project
    executable = python_executable or sys.executable
    return [executable, str(spec.entrypoint(entrypoint)), *[str(argument) for argument in arguments]]


@contextmanager
def temporary_python_paths(project: ProjectSpec | str) -> Iterator[None]:
    """Temporarily expose a self-contained project for a deliberate lazy import."""

    import sys

    spec = get_project(project) if isinstance(project, str) else project
    if spec.subprocess_only:
        raise RuntimeError(
            f"{spec.name} must run in a subprocess because its dependencies can conflict with XRL"
        )
    additions = [str(path) for path in spec.resolved_python_paths()]
    previous = list(sys.path)
    sys.path[:0] = additions
    try:
        yield
    finally:
        sys.path[:] = previous


def import_project_module(project: ProjectSpec | str, module_name: str):
    """Lazily import a module from a non-conflicting vendored project."""

    with temporary_python_paths(project):
        return importlib.import_module(module_name)
