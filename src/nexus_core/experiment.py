"""Reproducible Experiment 001 data generation and model ablations."""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterable

from .experience import Experience
from .simulator import Action, State, step

ACTIONS = tuple(action.value for action in Action)


@dataclass(frozen=True)
class ExperimentData:
    train: tuple[Experience, ...]
    validation: tuple[Experience, ...]
    test: tuple[Experience, ...]


def _episode(
    episode_id: str,
    *,
    seed: int,
    steps: int,
) -> list[Experience]:
    rng = random.Random(seed)
    state = State(
        moisture=rng.uniform(10.0, 90.0),
        light=rng.uniform(10.0, 90.0),
        growth=rng.uniform(0.0, 30.0),
    )
    records: list[Experience] = []
    for _ in range(steps):
        action = rng.choice(tuple(Action))
        next_state = step(state, action)
        # Persistence is a transparent reference prediction in the data record.
        # The learned model's own prediction is recorded later by UELCore.
        records.append(
            Experience(
                previous_state=state.as_tuple(),
                action=action.value,
                predicted_state=state.as_tuple(),
                observed_state=next_state.as_tuple(),
                source="synthetic_simulator",
                model_version="simulator-reference",
                verified=True,
                episode_id=episode_id,
            )
        )
        state = next_state
    return records


def generate_experiment_data(
    *,
    train_episodes: int = 120,
    validation_episodes: int = 24,
    test_episodes: int = 32,
    steps_per_episode: int = 20,
    seed: int = 2026,
) -> ExperimentData:
    """Create disjoint episode splits with deterministic random seeds."""
    counts = (train_episodes, validation_episodes, test_episodes, steps_per_episode)
    if any(value < 1 for value in counts):
        raise ValueError("episode counts and steps_per_episode must be positive")

    rng = random.Random(seed)
    total = train_episodes + validation_episodes + test_episodes
    episode_seeds = [rng.randrange(0, 2**31) for _ in range(total)]
    episodes = [
        _episode(f"episode-{index:04d}", seed=episode_seed, steps=steps_per_episode)
        for index, episode_seed in enumerate(episode_seeds)
    ]
    train_end = train_episodes
    validation_end = train_episodes + validation_episodes
    return ExperimentData(
        train=tuple(item for episode in episodes[:train_end] for item in episode),
        validation=tuple(
            item for episode in episodes[train_end:validation_end] for item in episode
        ),
        test=tuple(item for episode in episodes[validation_end:] for item in episode),
    )
