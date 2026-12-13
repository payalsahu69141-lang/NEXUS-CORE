"""Repeated-seed evaluation for delayed sequence generalization."""
from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Sequence

from .sequence_generalization_experiment import run_sequence_generalization_experiment
from .sequence_generalization_task import SequenceGeneralizationData


@dataclass(frozen=True)
class SequenceGeneralizationSeedResult:
    seed: int
    mean_memory_test_final_mse: float
    recurrent_test_final_mse: float
    mean_memory_validation_final_mse: float
    recurrent_validation_final_mse: float

    @property
    def test_mse_difference(self) -> float:
        """Recurrent minus mean-memory MSE; negative favors recurrent."""
        return self.recurrent_test_final_mse - self.mean_memory_test_final_mse


@dataclass(frozen=True)
class SequenceGeneralizationMultiSeedReport:
    results: tuple[SequenceGeneralizationSeedResult, ...]
    seed_count: int
    mean_test_mse_difference: float
    test_mse_difference_population_stddev: float
    recurrent_test_wins: int


def evaluate_sequence_generalization_multiple_seeds(
    data: SequenceGeneralizationData,
    seeds: Sequence[int],
    *,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_dim: int = 48,
    device: str = "cpu",
) -> SequenceGeneralizationMultiSeedReport:
    """Run paired model comparisons on identical fixed episode splits.

    Each seed trains both models against the same training episodes. The
    function reports aggregate test differences but never selects, promotes,
    or deploys a candidate. Keep an untouched dataset for final confirmation.
    """
    values = tuple(seeds)
    if not values:
        raise ValueError("at least one seed is required")
    if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in values):
        raise ValueError("seeds must be integers")
    if len(set(values)) != len(values):
        raise ValueError("seeds must be unique")

    results = []
    for seed in values:
        report = run_sequence_generalization_experiment(
            data,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            hidden_dim=hidden_dim,
            device=device,
        )
        results.append(SequenceGeneralizationSeedResult(
            seed=seed,
            mean_memory_test_final_mse=report.mean_memory_test_final_mse,
            recurrent_test_final_mse=report.recurrent_test_final_mse,
            mean_memory_validation_final_mse=report.mean_memory_validation_final_mse,
            recurrent_validation_final_mse=report.recurrent_validation_final_mse,
        ))

    differences = [item.test_mse_difference for item in results]
    if any(not math.isfinite(value) for value in differences):
        raise ValueError("model comparison produced non-finite metrics")
    return SequenceGeneralizationMultiSeedReport(
        results=tuple(results),
        seed_count=len(results),
        mean_test_mse_difference=statistics.fmean(differences),
        test_mse_difference_population_stddev=(
            statistics.pstdev(differences) if len(differences) > 1 else 0.0
        ),
        recurrent_test_wins=sum(value < 0.0 for value in differences),
    )
