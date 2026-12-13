"""Variable-valued delayed-order task for sequence transfer evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import random

from .experience import Experience


@dataclass(frozen=True)
class SequenceTransferData:
    train: tuple[Experience, ...]
    validation: tuple[Experience, ...]
    test: tuple[Experience, ...]
    train_max_steps: int
    validation_max_steps: int
    test_max_steps: int


def _make_split(
    prefix: str,
    count: int,
    rng: random.Random,
    *,
    gaps: tuple[int, ...],
) -> tuple[Experience, ...]:
    rows: list[Experience] = []
    for episode_index in range(count):
        episode_id = f"{prefix}-{episode_index:04d}"
        low_token = rng.uniform(10.0, 40.0)
        high_token = rng.uniform(60.0, 90.0)
        first_is_low = episode_index % 2 == 0
        first, second = (
            (low_token, high_token) if first_is_low else (high_token, low_token)
        )
        gap = rng.choice(gaps)
        observations = [(first, 50.0, 40.0)]
        observations.extend([(50.0, 50.0, 40.0)] * gap)
        observations.append((second, 50.0, 40.0))
        observations.append((50.0, 50.0, first))

        for step, observed in enumerate(observations):
            fixed_state = (50.0, 50.0, 40.0)
            rows.append(Experience(
                previous_state=fixed_state,
                action="WAIT",
                predicted_state=fixed_state,
                observed_state=observed,
                source="synthetic_variable_token_sequence_transfer",
                model_version="sequence-transfer-v1",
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


def generate_sequence_transfer_data(
    *,
    train_episodes: int = 160,
    validation_episodes: int = 40,
    test_episodes: int = 40,
    seed: int = 73129,
) -> SequenceTransferData:
    """Generate fresh continuous token values; test uses a longer unseen delay."""
    counts = (train_episodes, validation_episodes, test_episodes)
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1
           for value in counts):
        raise ValueError("episode counts must be positive integers")
    rng = random.Random(seed)
    train = _make_split("transfer-train", train_episodes, rng, gaps=(0, 1))
    validation = _make_split("transfer-validation", validation_episodes, rng, gaps=(0, 1))
    test = _make_split("transfer-test", test_episodes, rng, gaps=(3,))
    return SequenceTransferData(
        train=train,
        validation=validation,
        test=test,
        train_max_steps=_max_steps(train),
        validation_max_steps=_max_steps(validation),
        test_max_steps=_max_steps(test),
    )
