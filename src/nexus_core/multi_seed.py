"""Repeated-seed evaluation for controlled UEL candidate experiments."""
from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Sequence

from .adaptation_pipeline import build_candidate
from .experience import Experience
from .model import UELTransitionModel
from .robustness import RobustnessReport, evaluate_robustness


@dataclass(frozen=True)
class SeedEvaluation:
    seed: int
    validation_eligible: bool
    validation_mse: float
    robustness: RobustnessReport | None
    reason: str


@dataclass(frozen=True)
class MultiSeedReport:
    runs: tuple[SeedEvaluation, ...]
    eligible_runs: int
    robustness_passes: int
    robustness_pass_rate: float
    mean_candidate_test_mse: float | None
    candidate_test_mse_population_stddev: float | None


def evaluate_multiple_seeds(
    baseline_model: UELTransitionModel,
    training_experiences: Sequence[Experience],
    validation_experiences: Sequence[Experience],
    test_experiences: Sequence[Experience],
    seeds: Sequence[int],
    *,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    device: str = "cpu",
    min_verified_examples: int = 20,
    min_relative_improvement: float = 0.01,
    min_test_examples: int = 20,
    min_examples_per_action: int = 3,
    max_relative_regression: float = 0.05,
) -> MultiSeedReport:
    """Train independent candidates for each seed and report, never select.

    All candidates use the same caller-supplied episode splits. Test evaluation
    occurs only after each candidate's validation decision and never influences
    training, hyperparameters, or promotion. Reusing a holdout across many
    research runs can still lead to test-set overfitting; preserve a final
    untouched evaluation set for confirmatory work.
    """
    seed_values = tuple(seeds)
    if not seed_values:
        raise ValueError("at least one seed is required")
    if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seed_values):
        raise ValueError("seeds must be integers")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be unique")
    if not test_experiences:
        raise ValueError("test experiences must be non-empty")

    training_ids = {item.episode_id for item in training_experiences}
    validation_ids = {item.episode_id for item in validation_experiences}
    test_ids = {item.episode_id for item in test_experiences}
    if test_ids.intersection(training_ids | validation_ids):
        raise ValueError("test episode IDs must be disjoint from training and validation")

    results: list[SeedEvaluation] = []
    test_scores: list[float] = []
    for seed in seed_values:
        candidate_result = build_candidate(
            baseline_model,
            training_experiences,
            validation_experiences,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            device=device,
            min_verified_examples=min_verified_examples,
            min_relative_improvement=min_relative_improvement,
        )
        if not candidate_result.decision.eligible_for_staging:
            results.append(SeedEvaluation(
                seed=seed,
                validation_eligible=False,
                validation_mse=candidate_result.candidate_validation_mse,
                robustness=None,
                reason=candidate_result.decision.reason,
            ))
            continue

        robustness = evaluate_robustness(
            candidate_result,
            test_experiences,
            min_test_examples=min_test_examples,
            min_examples_per_action=min_examples_per_action,
            max_relative_regression=max_relative_regression,
            device=device,
        )
        test_scores.append(robustness.candidate_test_mse)
        results.append(SeedEvaluation(
            seed=seed,
            validation_eligible=True,
            validation_mse=candidate_result.candidate_validation_mse,
            robustness=robustness,
            reason=robustness.reason,
        ))

    eligible = sum(result.validation_eligible for result in results)
    passes = sum(
        result.robustness is not None and result.robustness.passed
        for result in results
    )
    return MultiSeedReport(
        runs=tuple(results),
        eligible_runs=eligible,
        robustness_passes=passes,
        robustness_pass_rate=passes / len(results),
        mean_candidate_test_mse=statistics.fmean(test_scores) if test_scores else None,
        candidate_test_mse_population_stddev=(
            statistics.pstdev(test_scores) if len(test_scores) > 1 else
            0.0 if test_scores else None
        ),
    )
