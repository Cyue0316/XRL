"""XRL analysis integration layer.

The modules in this package define the stable IDs, artifact layout, and
isolated adapters shared by Math RL and the vendored agentic/interpretability
projects under ``3rdparty``.  Optional third-party dependencies are imported
lazily so importing :mod:`verl` never changes the training environment.
"""

from xrl_analysis.artifacts import ArtifactLayout, initialize_artifacts, write_parquet
from xrl_analysis.identity import (
    canonical_fingerprint,
    make_sample_id,
    make_trajectory_id,
    make_turn_id,
)
from xrl_analysis.third_party import PROJECTS, get_project, project_status

__all__ = [
    "ArtifactLayout",
    "PROJECTS",
    "canonical_fingerprint",
    "get_project",
    "initialize_artifacts",
    "make_sample_id",
    "make_trajectory_id",
    "make_turn_id",
    "project_status",
    "write_parquet",
]
