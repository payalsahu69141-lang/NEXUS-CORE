"""Episode-safe preparation of verified UEL experiences for model training."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence

from .experience import Experience


@dataclass(frozen=True)
class ExperienceSplits:
    """Leakage-resistant train/validation/test partitions grouped by episode."""

    training: tuple[Experience, ...]
    validation: tuple[Experience, ...]
    test: tuple[Experience, ...]
    training_episode_ids: frozenset[str]
    validation_episode_ids: frozenset[str]
    test_episode_ids: frozenset[str]
    excluded_unverified: int

    @property
    def verified_examples(self) -> int:
        return len(self.training) + len(self.validation) + len(self.test)


def prepare_experience_splits(
    experiences: Sequence[Experience],
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 7,
) -> ExperienceSplits:
    """Split complete episodes, never individual rows, into three partitions.

    Unverified records are excluded. Record order inside each episode is
    preserved, and episodes are kept contiguous for recurrent-memory builders.
    The test partition is reserved for final reporting, not candidate selection.
    """
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(not math.isfinite(value) or value <= 0 for value in fractions):
        raise ValueError("split fractions must be finite and positive")
    if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("split fractions must sum to 1")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")

    groups: dict[str, list[Experience]] = {}
    excluded = 0
    for item in experiences:
        if not item.verified:
            excluded += 1
            continue
        if not item.episode_id:
            raise ValueError("verified experiences must have an episode_id")
        groups.setdefault(item.episode_id, []).append(item)

    episode_ids = list(groups)
    if len(episode_ids) < 3:
        raise ValueError("at least three verified episodes are required")

    random.Random(seed).shuffle(episode_ids)
    count = len(episode_ids)
    test_count = max(1, round(count * test_fraction))
    validation_count = max(1, round(count * validation_fraction))
    if test_count + validation_count >= count:
        # Preserve one training episode while keeping all three splits non-empty.
        if test_count >= validation_count and test_count > 1:
            test_count -= 1
        elif validation_count > 1:
            validation_count -= 1
        else:
            raise ValueError("not enough episodes for the requested split fractions")
    training_count = count - validation_count - test_count

    training_ids = episode_ids[:training_count]
    validation_ids = episode_ids[training_count:training_count + validation_count]
    test_ids = episode_ids[training_count + validation_count:]

    def flatten(ids: list[str]) -> tuple[Experience, ...]:
        return tuple(item for episode_id in ids for item in groups[episode_id])

    return ExperienceSplits(
        training=flatten(training_ids),
        validation=flatten(validation_ids),
        test=flatten(test_ids),
        training_episode_ids=frozenset(training_ids),
        validation_episode_ids=frozenset(validation_ids),
        test_episode_ids=frozenset(test_ids),
        excluded_unverified=excluded,
    )
