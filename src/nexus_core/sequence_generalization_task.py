"""Synthetic delayed-order task for testing sequence-length generalization."""
from __future__ import annotations

from dataclasses import dataclass
import random

from .experience import Experience


@dataclass(frozen=True)
class SequenceGeneralizationData:
    train: tuple[Experience, ...]
    validation: tuple[Experience, ...]
    test: tuple[Experience, ...]
    train_episode_count: int
    validation_episode_count: int
    test_episode_count: int
    train_max_steps: int
    validation_max_steps: int
    test_max_steps: int


def _make_split(
    prefix: str,
    episode_count: int,
    rng: random.Random,
    *,
    gaps: tuple[int, ...],
) -> tuple[Experience, ...]:
    orders = [(20.0, 80.0), (80.0, 20.0)] * ((episode_count + 1) // 2)
    orders = orders[:episode_count]
    rng.shuffle(orders)
    rows: list[Experience] = []
    for episode_index, order in enumerate(orders):
        episode_id = f"{prefix}-{episode_index:04d}"
        gap = rng.choice(gaps)
        observations = [(order[0], 50.0, 40.0)]
        observations.extend([(50.0, 50.0, 40.0)] * gap)
        observations.append((order[1], 50.0, 40.0))
        # The final outcome encodes which event arrived first.
        target = 20.0 if order[0] == 20.0 else 80.0
        observations.append((50.0, 50.0, target))
        for step, observed in enumerate(observations):
            fixed_state = (50.0, 50.0, 40.0)
            rows.append(Experience(
                previous_state=fixed_state,
                action="WAIT",
                predicted_state=fixed_state,
                observed_state=observed,
                source="synthetic_delayed_order_generalization",
                model_version="sequence-generalization-v1",
                verified=True,
                episode_id=episode_id,
                timestamp=f"{episode_id}-step-{step:02d}",
            ))
    return tuple(rows)


def _max_steps(records: tuple[Experience, ...]) -> int:
    counts: dict[str, int] = {}
    for item in records:
        counts[item.episode_id] = counts.get(item.episode_id, 0) + 1
    return max(counts.values(), default=0)


def generate_sequence_generalization_data(
    *,
    train_episodes: int = 160,
    validation_episodes: int = 40,
    test_episodes: int = 40,
    seed: int = 42017,
) -> SequenceGeneralizationData:
    """Train on 0/1-step gaps; test on a held-out 3-step delay."""
    counts = (train_episodes, validation_episodes, test_episodes)
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1
           for value in counts):
        raise ValueError("episode counts must be positive integers")
    rng = random.Random(seed)
    train = _make_split("delay-train", train_episodes, rng, gaps=(0, 1))
    validation = _make_split("delay-validation", validation_episodes, rng, gaps=(0, 1))
    test = _make_split("delay-test", test_episodes, rng, gaps=(3,))
    return SequenceGeneralizationData(
        train=train,
        validation=validation,
        test=test,
        train_episode_count=train_episodes,
        validation_episode_count=validation_episodes,
        test_episode_count=test_episodes,
        train_max_steps=_max_steps(train),
        validation_max_steps=_max_steps(validation),
        test_max_steps=_max_steps(test),
    )
