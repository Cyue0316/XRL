"""Utilities for turning rollout results into stable difficulty buckets."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DifficultyConfig:
    """Configuration for model-relative difficulty estimation.

    Buckets use the empirical success rate. A Beta prior additionally provides a
    continuous estimate that never reaches exactly zero or one. With the defaults
    and 1,024 rollouts, 0-204 correct answers are hard, 205-819 are medium, and
    820-1,024 are easy.
    """

    hard_max_success_rate: float = 0.20
    easy_min_success_rate: float = 0.80
    prior_alpha: float = 1.0
    prior_beta: float = 1.0

    def validate(self) -> None:
        if not (
            0.0
            < self.hard_max_success_rate
            < self.easy_min_success_rate
            < 1.0
        ):
            raise ValueError(
                "difficulty thresholds must satisfy "
                "0 < hard_max_success_rate < easy_min_success_rate < 1"
            )
        if self.prior_alpha <= 0.0 or self.prior_beta <= 0.0:
            raise ValueError("difficulty Beta-prior parameters must be positive")


def estimate_success_rate(
    correct_counts: np.ndarray | list[int],
    n_samples: int,
    config: DifficultyConfig,
) -> np.ndarray:
    """Return the posterior mean success probability for every prompt."""

    config.validate()
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")

    counts = np.asarray(correct_counts, dtype=np.int64)
    if counts.ndim != 1:
        raise ValueError("correct_counts must be one-dimensional")
    if np.any((counts < 0) | (counts > n_samples)):
        raise ValueError("correct_counts values must be between 0 and n_samples")

    return (counts + config.prior_alpha) / (
        n_samples + config.prior_alpha + config.prior_beta
    )


def add_difficulty_metadata(
    dataset: pd.DataFrame,
    correct_counts: np.ndarray | list[int],
    n_samples: int,
    config: DifficultyConfig,
) -> pd.DataFrame:
    """Attach mutually exclusive hard/medium/easy labels to a dataset copy."""

    counts = np.asarray(correct_counts, dtype=np.int64)
    if len(dataset) != len(counts):
        raise ValueError(
            f"dataset has {len(dataset)} rows but received {len(counts)} counts"
        )

    raw_success_rates = counts / n_samples
    scores = estimate_success_rate(counts, n_samples, config)
    labels = np.full(len(counts), "medium", dtype=object)
    # Use the empirical rate for bucket membership so the same threshold has a
    # useful interpretation even for tiny budgets such as 2 or 4 rollouts.
    labels[raw_success_rates <= config.hard_max_success_rate] = "hard"
    labels[raw_success_rates >= config.easy_min_success_rate] = "easy"

    result = dataset.copy()
    result["difficulty"] = labels
    result["difficulty_raw_success_rate"] = raw_success_rates
    result["difficulty_success_rate"] = scores
    # Normalized Bernoulli variance: 1.0 at p=0.5 and near 0 for saturated data.
    result["difficulty_rollout_variance_score"] = 4.0 * scores * (1.0 - scores)
    result["difficulty_num_correct"] = counts
    result["difficulty_num_samples"] = n_samples
    return result


def _max_mix_level(n_samples: int) -> int:
    """Largest power-of-two budget not exceeding n_samples."""

    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    return 2 ** int(math.floor(math.log2(n_samples)))


def mix_label_order(n_samples: int) -> list[str]:
    """All possible bucket labels for n_samples, ordered hardest to easiest.

    The chain is intractable@n, hard@K, ..., hard@2, mix@2 (exact center,
    only for even n), easy@2, ..., easy@K, trivial@n, where K is the largest
    power-of-two budget not exceeding n_samples.
    """

    max_level = _max_mix_level(n_samples)
    levels = []
    k = max_level
    while k >= 2:
        levels.append(k)
        k //= 2
    order = [f"intractable@{n_samples}"]
    order += [f"hard@{k}" for k in levels]
    if n_samples % 2 == 0:
        order.append("mix@2")
    order += [f"easy@{k}" for k in reversed(levels)]
    order.append(f"trivial@{n_samples}")
    return order


def mix_label_to_filename(label: str) -> str:
    """Filesystem-safe artifact name for a bucket label."""

    return label.replace("@", "_")


def add_mix_metadata(
    dataset: pd.DataFrame,
    correct_counts: np.ndarray | list[int],
    n_samples: int,
) -> pd.DataFrame:
    """Attach mutually exclusive difficulty labels to a dataset copy.

    Let c be the number of correct rollouts out of n_samples and
    m = min(c, n - c) the minority count. A prompt is intractable@n when
    c = 0, trivial@n when c = n, and hard@k / easy@k otherwise, where k = n/m rounded
    up to a power of two (the rollout budget at which its mixed nature first
    becomes visible): hard@k on the hard side (c < n/2), easy@k on the easy
    side (c > n/2). c = n/2 is the unsigned center "mix@2".

    The labels form a partition: every prompt lands in exactly one bucket, and
    the buckets are totally ordered along the difficulty axis. mix_onset is a
    signed scalar summary: -log2(k) for hard@k, +log2(k) for easy@k, 0 at the
    center, and one step beyond the finest band for the pure buckets.

    The ladder is exact when n_samples is a power of two; otherwise levels are
    clamped to the largest power of two not exceeding n_samples.
    """

    counts = np.asarray(correct_counts, dtype=np.int64)
    if len(dataset) != len(counts):
        raise ValueError(
            f"dataset has {len(dataset)} rows but received {len(counts)} counts"
        )
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if np.any((counts < 0) | (counts > n_samples)):
        raise ValueError("correct_counts values must be between 0 and n_samples")

    n = n_samples
    max_level = _max_mix_level(n)
    # Pure buckets sit one step beyond the finest mix band on the onset scale.
    pure_onset = math.log2(max_level) + 1.0

    minority = np.minimum(counts, n - counts)
    side = np.full(len(counts), "center", dtype=object)
    side[counts < n - counts] = "hard"
    side[counts > n - counts] = "easy"

    labels = np.empty(len(counts), dtype=object)
    levels = np.zeros(len(counts), dtype=np.int64)
    onset = np.zeros(len(counts), dtype=np.float64)

    fail_mask = counts == 0
    pass_mask = counts == n
    mixed_mask = ~fail_mask & ~pass_mask

    labels[fail_mask] = f"intractable@{n}"
    side[fail_mask] = "intractable"
    onset[fail_mask] = -pure_onset
    labels[pass_mask] = f"trivial@{n}"
    side[pass_mask] = "trivial"
    onset[pass_mask] = pure_onset

    if mixed_mask.any():
        mixed_minority = minority[mixed_mask]
        mixed_side = side[mixed_mask]
        mixed_levels = np.minimum(
            np.power(2, np.ceil(np.log2(n / mixed_minority)).astype(np.int64)),
            max_level,
        )
        prefix = np.where(
            mixed_side == "hard",
            "hard@",
            np.where(mixed_side == "easy", "easy@", "mix@"),
        )
        levels[mixed_mask] = mixed_levels
        onset[mixed_mask] = np.where(
            mixed_side == "hard", -1.0, np.where(mixed_side == "easy", 1.0, 0.0)
        ) * np.log2(mixed_levels)
        labels[mixed_mask] = np.array(
            [f"{p}{k}" for p, k in zip(prefix, mixed_levels)], dtype=object
        )

    raw_success_rates = counts / n
    scores = estimate_success_rate(counts, n, DifficultyConfig())

    result = dataset.copy()
    result["mix_label"] = labels
    result["mix_level"] = levels
    result["mix_side"] = side
    result["mix_onset"] = onset
    result["mix_minority_count"] = minority
    result["difficulty_raw_success_rate"] = raw_success_rates
    result["difficulty_success_rate"] = scores
    # Normalized Bernoulli variance: the GRPO group-signal proxy.
    result["difficulty_rollout_variance_score"] = 4.0 * scores * (1.0 - scores)
    result["difficulty_num_correct"] = counts
    result["difficulty_num_samples"] = n
    return result
