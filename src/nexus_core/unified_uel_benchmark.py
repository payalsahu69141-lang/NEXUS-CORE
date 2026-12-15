"""Composition benchmark for the three current synthetic UEL learning families.

This runner reuses the established two-family sequence benchmark and the
ordered-history multi-seed evaluator. It does not share weights across task
families or select, promote, or deploy a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .multi_task_benchmark import MultiTaskBenchmarkReport, run_multi_task_benchmark
from .ordered_history_multiseed import (
    OrderedHistoryMultiSeedReport,
    evaluate_ordered_history_multiple_seeds,
)
from .ordered_history_task import generate_ordered_history_data


@dataclass(frozen=True)
class UnifiedUELBenchmarkReport:
    sequence_families: MultiTaskBenchmarkReport
    ordered_history: OrderedHistoryMultiSeedReport
    family_names: tuple[str, str, str]
    total_model_runs: int


def run_unified_uel_benchmark(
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
) -> UnifiedUELBenchmarkReport:
    """Run delayed-order, variable-token, and ordered-history experiments.

    Each family has its own synthetic dataset and independently trained
    candidates. Validation remains the primary model-comparison signal;
    held-out test and order-probe scores are descriptive. Preserve a fresh,
    untouched holdout for confirmatory research.
    """
    seed_values = tuple(seeds)
    if not seed_values:
        raise ValueError("at least one model seed is required")
    if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seed_values):
        raise ValueError("model seeds must be integers")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("model seeds must be unique")

    sequence_report = run_multi_task_benchmark(
        seeds=seed_values,
        train_episodes=train_episodes,
        validation_episodes=validation_episodes,
        test_episodes=test_episodes,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        hidden_dim=hidden_dim,
        data_seed=data_seed,
        device=device,
    )
    ordered_data = generate_ordered_history_data(
        train_episodes=train_episodes,
        validation_episodes=validation_episodes,
        test_episodes=test_episodes,
        seed=data_seed + 2,
    )
    ordered_report = evaluate_ordered_history_multiple_seeds(
        ordered_data,
        seed_values,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        hidden_dim=hidden_dim,
        device=device,
    )
    return UnifiedUELBenchmarkReport(
        sequence_families=sequence_report,
        ordered_history=ordered_report,
        family_names=("delayed_order", "variable_token", "ordered_history"),
        total_model_runs=sequence_report.total_runs + ordered_report.seed_count,
    )
