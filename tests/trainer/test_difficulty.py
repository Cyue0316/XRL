import numpy as np
import pandas as pd
import pytest

from verl.trainer.difficulty import (
    DifficultyConfig,
    add_difficulty_metadata,
    estimate_success_rate,
)


def test_default_eight_rollout_buckets_are_stable_and_exhaustive():
    dataset = pd.DataFrame({"id": np.arange(9)})

    result = add_difficulty_metadata(
        dataset,
        correct_counts=np.arange(9),
        n_samples=8,
        config=DifficultyConfig(),
    )

    assert result.loc[result["difficulty"] == "hard", "id"].tolist() == [0, 1]
    assert result.loc[result["difficulty"] == "medium", "id"].tolist() == [2, 3, 4, 5, 6]
    assert result.loc[result["difficulty"] == "easy", "id"].tolist() == [7, 8]
    assert result["difficulty"].notna().all()


def test_beta_smoothing_avoids_zero_and_one_scores():
    scores = estimate_success_rate(
        [0, 8], n_samples=8, config=DifficultyConfig()
    )

    assert scores.tolist() == pytest.approx([0.1, 0.9])


def test_1024_rollout_boundaries_match_twenty_eighty_scheme():
    dataset = pd.DataFrame({"correct_count": [0, 204, 205, 819, 820, 1024]})

    result = add_difficulty_metadata(
        dataset,
        correct_counts=dataset["correct_count"].to_numpy(),
        n_samples=1024,
        config=DifficultyConfig(),
    )

    assert result["difficulty"].tolist() == [
        "hard",
        "hard",
        "medium",
        "medium",
        "easy",
        "easy",
    ]
    assert result["difficulty_rollout_variance_score"].between(0.0, 1.0).all()


def test_two_rollout_bucket_uses_raw_rate_not_smoothed_rate():
    dataset = pd.DataFrame({"correct_count": [0, 1, 2]})

    result = add_difficulty_metadata(
        dataset,
        correct_counts=dataset["correct_count"].to_numpy(),
        n_samples=2,
        config=DifficultyConfig(),
    )

    assert result["difficulty"].tolist() == ["hard", "medium", "easy"]


@pytest.mark.parametrize(
    "config",
    [
        DifficultyConfig(
            hard_max_success_rate=0.8, easy_min_success_rate=0.7
        ),
        DifficultyConfig(prior_alpha=0.0),
    ],
)
def test_invalid_config_is_rejected(config):
    with pytest.raises(ValueError):
        estimate_success_rate([0], n_samples=1, config=config)
