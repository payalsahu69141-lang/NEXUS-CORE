"""Chronological and episode-safe splits plus train-only standardization."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import random
from typing import Sequence

from .scientific_data import ScientificObservation, ScientificTransition


@dataclass(frozen=True)
class ScientificTransitionSplits:
    training: tuple[ScientificTransition, ...]
    validation: tuple[ScientificTransition, ...]
    test: tuple[ScientificTransition, ...]
    training_episodes: frozenset[str]
    validation_episodes: frozenset[str]
    test_episodes: frozenset[str]


def split_scientific_transitions(
    transitions: Sequence[ScientificTransition], *, seed: int = 7,
    train_fraction: float = 0.70, validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> ScientificTransitionSplits:
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(not math.isfinite(x) or x <= 0 for x in fractions) or not math.isclose(sum(fractions), 1.0, abs_tol=1e-9):
        raise ValueError("split fractions must be positive and sum to 1")
    groups: dict[tuple[str, str, str], list[ScientificTransition]] = {}
    for item in transitions:
        groups.setdefault((item.dataset_id, item.entity_id, item.episode_id), []).append(item)
    keys = list(groups)
    if len(keys) < 3:
        raise ValueError("at least three independent episode groups are required")
    random.Random(seed).shuffle(keys)
    n_test, n_val = max(1, round(len(keys) * test_fraction)), max(1, round(len(keys) * validation_fraction))
    if n_test + n_val >= len(keys):
        raise ValueError("not enough episode groups for three splits")
    selected = (keys[:len(keys)-n_test-n_val], keys[len(keys)-n_test-n_val:len(keys)-n_test], keys[len(keys)-n_test:])
    def flatten(part):
        return tuple(row for key in part for row in groups[key])
    def labels(part):
        return frozenset("|".join(key) for key in part)
    return ScientificTransitionSplits(
        flatten(selected[0]), flatten(selected[1]), flatten(selected[2]),
        labels(selected[0]), labels(selected[1]), labels(selected[2]),
    )


@dataclass(frozen=True)
class ChronologicalObservationSplits:
    training: tuple[ScientificObservation, ...]
    validation: tuple[ScientificObservation, ...]
    test: tuple[ScientificObservation, ...]


def split_observations_chronologically(
    observations: Sequence[ScientificObservation], *,
    training_end: str, validation_end: str,
) -> ChronologicalObservationSplits:
    """Strict time-ordered split; observations at boundaries go to later split.

    Each output must be converted to transitions independently, preventing
    transitions from crossing train/validation/test boundaries.
    """
    train_cut = datetime.fromisoformat(training_end.replace("Z", "+00:00"))
    val_cut = datetime.fromisoformat(validation_end.replace("Z", "+00:00"))
    if train_cut.tzinfo is None or val_cut.tzinfo is None or train_cut >= val_cut:
        raise ValueError("split boundaries must be timezone-aware and increasing")
    if not observations:
        raise ValueError("observations must not be empty")

    # Timestamp uniqueness is a per-stream property, not a global one:
    # independent sensors/entities may legitimately report at the same instant.
    stream_times: dict[tuple[str, str, str], set[datetime]] = {}
    parsed_rows = []
    for row in observations:
        ts = datetime.fromisoformat(row.timestamp.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            raise ValueError("observation timestamps must be timezone-aware")
        stream_key = (row.dataset_id, row.entity_id, row.episode_id)
        seen = stream_times.setdefault(stream_key, set())
        if ts in seen:
            raise ValueError(
                "duplicate timestamp within dataset/entity/episode stream; "
                "resolve duplicates before splitting"
            )
        seen.add(ts)
        parsed_rows.append((row, ts))

    ordered_pairs = sorted(parsed_rows, key=lambda pair: pair[1])
    ordered = [row for row, _ in ordered_pairs]
    times = [ts for _, ts in ordered_pairs]
    return ChronologicalObservationSplits(
        tuple(row for row, ts in zip(ordered, times) if ts < train_cut),
        tuple(row for row, ts in zip(ordered, times) if train_cut <= ts < val_cut),
        tuple(row for row, ts in zip(ordered, times) if ts >= val_cut),
    )


@dataclass(frozen=True)
class TrainOnlyStandardizer:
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
        if any(not math.isfinite(value) for col in columns for value in col):
            raise ValueError("training states must be finite")
        means = tuple(sum(col) / len(col) for col in columns)
        scales = tuple(math.sqrt(sum((v-means[i])**2 for v in col)/len(col)) or 1.0 for i,col in enumerate(columns))
        return cls(means, scales)

    def transform(self, states: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
        if any(len(row) != len(self.mean) for row in states):
            raise ValueError("state dimension does not match fitted scaler")
        return tuple(tuple((float(v)-m)/s for v,m,s in zip(row,self.mean,self.scale)) for row in states)
