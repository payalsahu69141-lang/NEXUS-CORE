"""Repeated-seed evaluation for recurrent ordered-history learning."""
from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Sequence

from .ordered_history_experiment import run_ordered_history_experiment
from .ordered_history_task import OrderedHistoryData


@dataclass(frozen=True)
class OrderedHistorySeedResult:
    seed: int
    mean_memory_test_mse: float
    recurrent_test_mse: float
    mean_memory_order_probe_mse: float
    recurrent_order_probe_mse: float
    mean_memory_validation_mse: float
    recurrent_validation_mse: float

    @property
    def test_mse_difference(self) -> float:
        """Recurrent minus mean-memory MSE; negative favors recurrent."""
        return self.recurrent_test_mse - self.mean_memory_test_mse


@dataclass(frozen=True)
class OrderedHistoryMultiSeedReport:
    results: tuple[OrderedHistorySeedResult, ...]
    mean_test_mse_difference: float
    test_mse_difference_population_stddev: float
    recurrent_test_wins: int
    recurrent_order_probe_wins: int
    seed_count: int


def evaluate_ordered_history_multiple_seeds(
    data: OrderedHistoryData,
    seeds: Sequence[int],
    *,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_dim: int = 48,
    device: str = "cpu",
) -> OrderedHistoryMultiSeedReport:
    """Compare recurrent and mean-memory models over paired, fixed data splits.

    Every seed uses identical train/validation/test episodes for both models.
    Results are descriptive only: no model is selected, promoted, or deployed.
    Keep a separate untouched holdout for final confirmatory evaluation.
    """
    seed_values = tuple(seeds)
    if not seed_values:
        raise ValueError("at least one seed is required")
    if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seed_values):
        raise ValueError("seeds must be integers")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be unique")

    results = []
    for seed in seed_values:
        report = run_ordered_history_experiment(
            data,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            hidden_dim=hidden_dim,
            device=device,
        )
        results.append(OrderedHistorySeedResult(
            seed=seed,
            mean_memory_test_mse=report.mean_memory_test_mse,
            recurrent_test_mse=report.recurrent_test_mse,
            mean_memory_order_probe_mse=report.mean_memory_order_probe_mse,
            recurrent_order_probe_mse=report.recurrent_order_probe_mse,
            mean_memory_validation_mse=report.mean_memory_validation_mse,
            recurrent_validation_mse=report.recurrent_validation_mse,
        ))

    differences = [item.test_mse_difference for item in results]
    probe_wins = sum(
        item.recurrent_order_probe_mse < item.mean_memory_order_probe_mse
        for item in results
    )
    return OrderedHistoryMultiSeedReport(
        results=tuple(results),
        mean_test_mse_difference=statistics.fmean(differences),
        test_mse_difference_population_stddev=(
            statistics.pstdev(differences) if len(differences) > 1 else 0.0
        ),
        recurrent_test_wins=sum(value < 0.0 for value in differences),
        recurrent_order_probe_wins=probe_wins,
        seed_count=len(results),
    )
