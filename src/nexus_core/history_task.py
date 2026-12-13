"""Synthetic partially observed task for testing within-episode memory.

This task is deliberately artificial: identical current states and actions can
have different outcomes depending on an earlier observation in the episode.
It is a diagnostic testbed, not a model of a real-world system.
"""
from __future__ import annotations

from dataclasses import dataclass
import random

from .experience import Experience


@dataclass(frozen=True)
class HistoryTaskData:
    train: tuple[Experience, ...]
    validation: tuple[Experience, ...]
    test: tuple[Experience, ...]


def _make_episode(episode_id: str, *, seed: int, steps: int) -> tuple[Experience, ...]:
    if steps < 2:
        raise ValueError("history task episodes must contain at least two steps")
    rng = random.Random(seed)
    mode = rng.choice((20.0, 80.0))
    records: list[Experience] = []
    previous = (50.0, 50.0, 40.0)
    for index in range(steps):
        if index == 0:
            observed = (mode, 50.0, 40.0)
        else:
            # Current state/action are identical across modes. The target can
            # only be disambiguated from the earlier episode observation.
            observed = (50.0, 50.0, mode)
        records.append(Experience(
            previous_state=previous, action="WAIT", predicted_state=previous,
            observed_state=observed, source="synthetic_history_task",
            model_version="history-task-v1", verified=True,
            episode_id=episode_id, timestamp=f"{episode_id}-step-{index:04d}",
        ))
        previous = observed
    return tuple(records)


def _make_split(prefix: str, *, count: int, steps: int, rng: random.Random) -> tuple[Experience, ...]:
    records: list[Experience] = []
    for index in range(count):
        episode_seed = rng.randrange(0, 2**31)
        records.extend(_make_episode(
            f"{prefix}-{index:04d}", seed=episode_seed, steps=steps
        ))
    return tuple(records)


def generate_history_task_data(
    *, train_episodes: int = 160, validation_episodes: int = 40,
    test_episodes: int = 40, steps_per_episode: int = 4, seed: int = 7301,
) -> HistoryTaskData:
    """Generate deterministic episode-disjoint splits for memory ablation."""
    counts = (train_episodes, validation_episodes, test_episodes)
    if any(count < 1 for count in counts):
        raise ValueError("all split episode counts must be positive")
    if steps_per_episode < 2:
        raise ValueError("steps_per_episode must be at least 2")
    rng = random.Random(seed)
    return HistoryTaskData(
        train=_make_split("history-train", count=train_episodes, steps=steps_per_episode, rng=rng),
        validation=_make_split("history-validation", count=validation_episodes, steps=steps_per_episode, rng=rng),
        test=_make_split("history-test", count=test_episodes, steps=steps_per_episode, rng=rng),
    )
