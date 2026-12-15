"""Episode-safe partitioning and train-only scaling for scientific transitions."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence

from .scientific_data import ScientificTransition


@dataclass(frozen=True)
class ScientificTransitionSplits:
    training: tuple[ScientificTransition, ...]
    validation: tuple[ScientificTransition, ...]
    test: tuple[ScientificTransition, ...]
    training_episodes: frozenset[str]
    validation_episodes: frozenset[str]
    test_episodes: frozenset[str]


def split_scientific_transitions(
    transitions: Sequence[ScientificTransition],
    *,
    seed: int = 7,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> ScientificTransitionSplits:
    """Assign complete dataset/entity/episode groups to exactly one split."""
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(not math.isfinite(x) or x <= 0 for x in fractions):
        raise ValueError("split fractions must be finite and positive")
    if not math.isclose(sum(fractions), 1.0, abs_tol=1e-9):
        raise ValueError("split fractions must sum to 1")
    groups: dict[tuple[str, str, str], list[ScientificTransition]] = {}
    for item in transitions:
        key = (item.dataset_id, item.entity_id, item.episode_id)
        groups.setdefault(key, []).append(item)
    keys = list(groups)
    if len(keys) < 3:
        raise ValueError("at least three independent episode groups are required")
    random.Random(seed).shuffle(keys)
    n_test = max(1, round(len(keys) * test_fraction))
    n_val = max(1, round(len(keys) * validation_fraction))
    if n_test + n_val >= len(keys):
        if n_test > n_val and n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            raise ValueError("not enough episode groups for three splits")
    n_train = len(keys) - n_val - n_test
    key_splits = (
        keys[:n_train],
        keys[n_train:n_train + n_val],
        keys[n_train + n_val:],
    )
    def flatten(selected):
        return tuple(item for key in selected for item in groups[key])
    def labels(selected):
        return frozenset("|".join(key) for key in selected)
    return ScientificTransitionSplits(
        training=flatten(key_splits[0]),
        validation=flatten(key_splits[1]),
        test=flatten(key_splits[2]),
        training_episodes=labels(key_splits[0]),
        validation_episodes=labels(key_splits[1]),
        test_episodes=labels(key_splits[2]),
    )


@dataclass(frozen=True)
class TrainOnlyStandardizer:
    """Per-feature z-score parameters fitted on training states only."""

    mean: tuple[float, ...]
    scale: tuple[float, ...]

    @classmethod
    def fit(cls, states: Sequence[Sequence[float]]) -> "TrainOnlyStandardizer":
        if not states or not states[0]:
            raise ValueError("training states must be non-empty")
        width = len(states[0])
        if any(len(row) != width for row in states):
            raise ValueError("all states must have the same feature dimension")
        columns = [[float(row[i]) for row in states] for i in range(width)]
        if any(not math.isfinite(value) for column in columns for value in column):
            raise ValueError("training states must be finite")
        means = tuple(sum(column) / len(column) for column in columns)
        scales = tuple(
            math.sqrt(sum((value - means[i]) ** 2 for value in column) / len(column)) or 1.0
            for i, column in enumerate(columns)
        )
        return cls(mean=means, scale=scales)

    def transform(self, states: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
        if any(len(row) != len(self.mean) for row in states):
            raise ValueError("state dimension does not match fitted scaler")
        return tuple(
            tuple((float(value) - mean) / scale for value, mean, scale in zip(row, self.mean, self.scale))
            for row in states
        )
