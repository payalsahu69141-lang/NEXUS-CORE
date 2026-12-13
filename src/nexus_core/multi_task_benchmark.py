"""Paired multi-family benchmark for ordered-history sequence models.

Each model is trained independently within each task family. This is a
cross-family robustness benchmark, not cross-family weight transfer.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Sequence

from .sequence_generalization_task import generate_sequence_generalization_data
from .sequence_generalization_experiment import run_sequence_generalization_experiment
from .sequence_transfer_task import generate_sequence_transfer_data
from .sequence_transfer_experiment import run_sequence_transfer_experiment


@dataclass(frozen=True)
class MultiTaskFamilyResult:
    family: str
    run_count: int
    mean_memory_test_mse: float
    recurrent_test_mse: float
    mean_test_mse_difference: float
    recurrent_wins: int


@dataclass(frozen=True)
class MultiTaskBenchmarkReport:
    family_results: tuple[MultiTaskFamilyResult, ...]
    seeds: tuple[int, ...]
    total_runs: int
    aggregate_mean_test_mse_difference: float
    aggregate_recurrent_wins: int
    aggregate_recurrent_win_rate: float


def run_multi_task_benchmark(
    *,
    seeds: Sequence[int] = (11, 29, 47),
    train_episodes: int = 160,
    validation_episodes: int = 40,
    test_episodes: int = 40,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_dim: int = 48,
    data_seed: int = 84211,
    device: str = "cpu",
) -> MultiTaskBenchmarkReport:
    """Compare mean-memory and GRU models across two synthetic task families.

    The delayed-order and variable-token datasets use separate deterministic
    data seeds. For every family and model seed, both architectures receive
    the same family-specific train/validation/test episodes.
    """
    seed_values = tuple(seeds)
    if not seed_values:
        raise ValueError("at least one model seed is required")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in seed_values):
        raise ValueError("model seeds must be integers")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("model seeds must be unique")
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1
           for value in (train_episodes, validation_episodes, test_episodes, epochs, batch_size, hidden_dim)):
        raise ValueError("episode counts and training dimensions must be positive integers")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not isinstance(data_seed, int) or isinstance(data_seed, bool):
        raise ValueError("data_seed must be an integer")

    delayed = generate_sequence_generalization_data(
        train_episodes=train_episodes,
        validation_episodes=validation_episodes,
        test_episodes=test_episodes,
        seed=data_seed,
    )
    variable = generate_sequence_transfer_data(
        train_episodes=train_episodes,
        validation_episodes=validation_episodes,
        test_episodes=test_episodes,
        seed=data_seed + 1,
    )

    families = (
        ("delayed_order", delayed, run_sequence_generalization_experiment),
        ("variable_token", variable, run_sequence_transfer_experiment),
    )
    summaries = []
    all_differences = []
    for family_name, data, runner in families:
        differences = []
        baseline_scores = []
        recurrent_scores = []
        for seed in seed_values:
            report = runner(
                data,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                hidden_dim=hidden_dim,
                device=device,
            )
            difference = report.test_mse_difference
            baseline_score = report.mean_memory_test_final_mse
            recurrent_score = report.recurrent_test_final_mse
            if not all(math.isfinite(value) and value >= 0
                       for value in (baseline_score, recurrent_score)):
                raise ValueError("benchmark produced invalid test metrics")
            if not math.isfinite(difference):
                raise ValueError("benchmark produced a non-finite comparison")
            differences.append(difference)
            baseline_scores.append(baseline_score)
            recurrent_scores.append(recurrent_score)
        all_differences.extend(differences)
        summaries.append(MultiTaskFamilyResult(
            family=family_name,
            run_count=len(differences),
            mean_memory_test_mse=statistics.fmean(baseline_scores),
            recurrent_test_mse=statistics.fmean(recurrent_scores),
            mean_test_mse_difference=statistics.fmean(differences),
            recurrent_wins=sum(value < 0 for value in differences),
        ))

    wins = sum(value < 0 for value in all_differences)
    return MultiTaskBenchmarkReport(
        family_results=tuple(summaries),
        seeds=seed_values,
        total_runs=len(all_differences),
        aggregate_mean_test_mse_difference=statistics.fmean(all_differences),
        aggregate_recurrent_wins=wins,
        aggregate_recurrent_win_rate=wins / len(all_differences),
    )
