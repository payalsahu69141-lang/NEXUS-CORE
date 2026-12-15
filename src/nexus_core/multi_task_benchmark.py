"""Paired multi-family benchmark for ordered-history sequence models.

Validation metrics are the primary descriptive comparison. Held-out test
metrics remain separately reported and must not drive model selection.
Each model is trained independently within each task family; this is not
cross-family weight transfer.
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
    mean_memory_validation_mse: float
    recurrent_validation_mse: float
    mean_validation_mse_difference: float
    recurrent_validation_wins: int


@dataclass(frozen=True)
class MultiTaskBenchmarkReport:
    family_results: tuple[MultiTaskFamilyResult, ...]
    seeds: tuple[int, ...]
    total_runs: int
    aggregate_mean_test_mse_difference: float
    aggregate_recurrent_wins: int
    aggregate_recurrent_win_rate: float
    aggregate_mean_validation_mse_difference: float
    aggregate_recurrent_validation_wins: int
    aggregate_recurrent_validation_win_rate: float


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

    Validation differences/wins are the primary comparison. Test differences
    are retained as a separate held-out descriptive result; do not use repeated
    test comparisons to tune settings or choose a model.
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
    all_test_differences = []
    all_validation_differences = []
    for family_name, data, runner in families:
        test_differences = []
        validation_differences = []
        baseline_test_scores = []
        recurrent_test_scores = []
        baseline_validation_scores = []
        recurrent_validation_scores = []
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
            test_difference = report.test_mse_difference
            validation_difference = (
                report.recurrent_validation_final_mse
                - report.mean_memory_validation_final_mse
            )
            baseline_test = report.mean_memory_test_final_mse
            recurrent_test = report.recurrent_test_final_mse
            baseline_validation = report.mean_memory_validation_final_mse
            recurrent_validation = report.recurrent_validation_final_mse
            metrics = (
                baseline_test, recurrent_test,
                baseline_validation, recurrent_validation,
                test_difference, validation_difference,
            )
            if not all(math.isfinite(value) and (index >= 4 or value >= 0)
                       for index, value in enumerate(metrics)):
                raise ValueError("benchmark produced invalid metrics")

            test_differences.append(test_difference)
            validation_differences.append(validation_difference)
            baseline_test_scores.append(baseline_test)
            recurrent_test_scores.append(recurrent_test)
            baseline_validation_scores.append(baseline_validation)
            recurrent_validation_scores.append(recurrent_validation)

        all_test_differences.extend(test_differences)
        all_validation_differences.extend(validation_differences)
        summaries.append(MultiTaskFamilyResult(
            family=family_name,
            run_count=len(test_differences),
            mean_memory_test_mse=statistics.fmean(baseline_test_scores),
            recurrent_test_mse=statistics.fmean(recurrent_test_scores),
            mean_test_mse_difference=statistics.fmean(test_differences),
            recurrent_wins=sum(value < 0 for value in test_differences),
            mean_memory_validation_mse=statistics.fmean(baseline_validation_scores),
            recurrent_validation_mse=statistics.fmean(recurrent_validation_scores),
            mean_validation_mse_difference=statistics.fmean(validation_differences),
            recurrent_validation_wins=sum(value < 0 for value in validation_differences),
        ))

    test_wins = sum(value < 0 for value in all_test_differences)
    validation_wins = sum(value < 0 for value in all_validation_differences)
    return MultiTaskBenchmarkReport(
        family_results=tuple(summaries),
        seeds=seed_values,
        total_runs=len(all_test_differences),
        aggregate_mean_test_mse_difference=statistics.fmean(all_test_differences),
        aggregate_recurrent_wins=test_wins,
        aggregate_recurrent_win_rate=test_wins / len(all_test_differences),
        aggregate_mean_validation_mse_difference=statistics.fmean(all_validation_differences),
        aggregate_recurrent_validation_wins=validation_wins,
        aggregate_recurrent_validation_win_rate=validation_wins / len(all_validation_differences),
    )
