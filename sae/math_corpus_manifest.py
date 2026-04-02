"""Default list of math-related Parquet sources under `datasets/`.

Used by `python -m sae.extract_math_corpus` to sweep multiple files in one run.
Paths are relative to the repository root (``--repo-root``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CorpusSource:
    """One Parquet file and which text column to feed the model."""

    relpath: str
    text_column: str | None = None
    """If None, pick the first available among prompt / problem / question."""


# Top-level train/test splits only (excludes gsm8k/Qwen*/curriculum shards).
DEFAULT_MATH_CORPUS_SOURCES: tuple[CorpusSource, ...] = (
    CorpusSource("datasets/openr1_math/train.parquet", "problem"),
    CorpusSource("datasets/gsm8k/train.parquet", "prompt"),
    CorpusSource("datasets/gsm8k/test.parquet", "prompt"),
    CorpusSource("datasets/math/train.parquet", "prompt"),
    CorpusSource("datasets/math/test.parquet", "prompt"),
    CorpusSource("datasets/dapo_math/train.parquet", "prompt"),
    CorpusSource("datasets/minervamath/test.parquet", "prompt"),
    CorpusSource("datasets/math500/test.parquet", "problem"),
    CorpusSource("datasets/aime2024/test.parquet", "problem"),
    CorpusSource("datasets/amc/test.parquet", "problem"),
    CorpusSource("datasets/olympiadbench/test.parquet", "prompt"),
)


def infer_text_column(column_names: list[str]) -> str:
    for name in ("prompt", "problem", "question"):
        if name in column_names:
            return name
    raise ValueError(
        f"No known text column in {column_names}; expected one of prompt, problem, question."
    )
