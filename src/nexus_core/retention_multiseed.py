"""Repeated-seed aggregation for the synthetic sequential-retention diagnostic."""
from __future__ import annotations

from dataclasses import dataclass
import statistics
from typing import Sequence

from .retention import RetentionReport, run_retention_experiment
from .sequential_task import generate_sequential_task_data


@dataclass(frozen=True)
class RetentionSeedResult:
    seed: int
    report: RetentionReport


@dataclass(frozen=True)
class MultiSeedRetentionReport:
    runs: tuple[RetentionSeedResult, ...]
    seed_count: int
    mean_sequential_forgetting: float
    std_sequential_forgetting: float
    mean_replay_forgetting: float
    std_replay_forgetting: float
    mean_replay_retention_gain: float
    std_replay_retention_gain: float


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    return statistics.fmean(values), statistics.pstdev(values)


def evaluate_retention_multiple_seeds(
    seeds: Sequence[int] = (11, 29, 47),
    *,
    train_episodes: int = 80,
    test_episodes: int = 24,
    steps_per_episode: int = 4,
    epochs_per_task: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_dim: int = 32,
    data_seed: int = 8402,
    device: str = "cpu",
) -> MultiSeedRetentionReport:
    """Run independent synthetic retention trials and aggregate test metrics.

    Each seed gets separately generated task episodes and model initialization.
    Test scores are descriptive only and must not be used to tune settings.
    The underlying replay arm is a rehearsal baseline with additional Task A
    examples in Stage B, not a compute-matched comparison.
    """
    seed_values = tuple(seeds)
    if not seed_values:
        raise ValueError("at least one seed is required")
    if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seed_values):
        raise ValueError("seeds must be integers")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be unique")

    runs: list[RetentionSeedResult] = []
    for seed in seed_values:
        data = generate_sequential_task_data(
            train_episodes=train_episodes,
            test_episodes=test_episodes,
            steps_per_episode=steps_per_episode,
            seed=data_seed + seed,
        )
        report = run_retention_experiment(
            data,
            seed=seed,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            learning_rate=learning_rate,
            hidden_dim=hidden_dim,
            device=device,
        )
        runs.append(RetentionSeedResult(seed=seed, report=report))

    sequential_mean, sequential_std = _mean_std(
        [item.report.sequential_forgetting for item in runs]
    )
    replay_mean, replay_std = _mean_std(
        [item.report.replay_forgetting for item in runs]
    )
    gain_mean, gain_std = _mean_std(
        [item.report.replay_retention_gain for item in runs]
    )
    return MultiSeedRetentionReport(
        runs=tuple(runs),
        seed_count=len(runs),
        mean_sequential_forgetting=sequential_mean,
        std_sequential_forgetting=sequential_std,
        mean_replay_forgetting=replay_mean,
        std_replay_forgetting=replay_std,
        mean_replay_retention_gain=gain_mean,
        std_replay_retention_gain=gain_std,
    )
