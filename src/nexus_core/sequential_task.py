"""Synthetic sequential-task data for retention and replay experiments."""
from __future__ import annotations

from dataclasses import dataclass
import random

from .experience import Experience


@dataclass(frozen=True)
class SequentialTaskData:
    task_a_train: tuple[Experience, ...]
    task_a_test: tuple[Experience, ...]
    task_b_train: tuple[Experience, ...]
    task_b_test: tuple[Experience, ...]


def _episode(task: str, episode_id: str, seed: int, steps: int) -> tuple[Experience, ...]:
    rng = random.Random(seed)
    records = []
    for index in range(steps):
        if task == "A":
            x = rng.uniform(10.0, 30.0)
            target_x = min(100.0, x + 8.0)
        elif task == "B":
            x = rng.uniform(70.0, 90.0)
            target_x = max(0.0, x - 8.0)
        else:
            raise ValueError("task must be A or B")
        y = rng.uniform(20.0, 80.0)
        z = rng.uniform(20.0, 80.0)
        state = (x, y, z)
        target = (target_x, y, z)
        records.append(Experience(
            previous_state=state, action="WAIT", predicted_state=state,
            observed_state=target, source="synthetic_sequential_task",
            model_version="sequential-task-v1", verified=True,
            episode_id=episode_id, timestamp=f"{episode_id}-step-{index:04d}",
        ))
    return tuple(records)


def _split(task: str, prefix: str, count: int, steps: int, rng: random.Random):
    rows = []
    for index in range(count):
        rows.extend(_episode(
            task, f"{prefix}-{index:04d}", rng.randrange(0, 2**31), steps
        ))
    return tuple(rows)


def generate_sequential_task_data(
    *, train_episodes: int = 80, test_episodes: int = 24,
    steps_per_episode: int = 4, seed: int = 8402,
) -> SequentialTaskData:
    """Generate task-disjoint episode IDs and separated input domains."""
    if train_episodes < 1 or test_episodes < 1 or steps_per_episode < 1:
        raise ValueError("episode counts and steps must be positive")
    rng = random.Random(seed)
    return SequentialTaskData(
        task_a_train=_split("A", "seq-a-train", train_episodes, steps_per_episode, rng),
        task_a_test=_split("A", "seq-a-test", test_episodes, steps_per_episode, rng),
        task_b_train=_split("B", "seq-b-train", train_episodes, steps_per_episode, rng),
        task_b_test=_split("B", "seq-b-test", test_episodes, steps_per_episode, rng),
    )
