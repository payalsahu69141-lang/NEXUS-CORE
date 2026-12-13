"""Paired-seed comparison of uniform and error-prioritized UEL training."""
from __future__ import annotations

from dataclasses import dataclass
import statistics
from typing import Sequence

from .adaptation_pipeline import build_candidate
from .adaptive_sampling import build_prioritized_candidate
from .experience import Experience
from .model import UELTransitionModel
from .robustness import RobustnessReport, evaluate_robustness
from .training import evaluate_model


@dataclass(frozen=True)
class AdaptiveComparisonRun:
    seed: int
    uniform_validation_mse: float
    adaptive_validation_mse: float
    uniform_test_mse: float
    adaptive_test_mse: float
    uniform_robustness: RobustnessReport | None
    adaptive_robustness: RobustnessReport | None


@dataclass(frozen=True)
class AdaptiveComparisonReport:
    runs: tuple[AdaptiveComparisonRun, ...]
    mean_uniform_test_mse: float
    mean_adaptive_test_mse: float
    mean_test_mse_difference: float
    adaptive_lower_test_mse_runs: int
    uniform_robustness_passes: int
    adaptive_robustness_passes: int


def compare_adaptive_training(
    baseline_model: UELTransitionModel,
    training_experiences: Sequence[Experience],
    validation_experiences: Sequence[Experience],
    test_experiences: Sequence[Experience],
    seeds: Sequence[int],
    *,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    alpha: float = 0.5,
    device: str = "cpu",
    min_verified_examples: int = 20,
    min_relative_improvement: float = 0.01,
    min_test_examples: int = 20,
    min_examples_per_action: int = 3,
    max_relative_regression: float = 0.05,
) -> AdaptiveComparisonReport:
    """Compare paired candidates; test scores are reporting-only, never selection.

    Both methods receive the same baseline, episode splits and seed per pair.
    The test split is evaluated only after both candidates have been trained
    and their validation decisions recorded. No candidate is selected/promoted.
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

    train_ids = {item.episode_id for item in training_experiences}
    validation_ids = {item.episode_id for item in validation_experiences}
    test_ids = {item.episode_id for item in test_experiences}
    if train_ids.intersection(validation_ids):
        raise ValueError("training and validation episode IDs must be disjoint")
    if test_ids.intersection(train_ids | validation_ids):
        raise ValueError("test episode IDs must be disjoint from training and validation")

    runs: list[AdaptiveComparisonRun] = []
    for seed in seed_values:
        uniform = build_candidate(
            baseline_model, training_experiences, validation_experiences,
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
            seed=seed, device=device, min_verified_examples=min_verified_examples,
            min_relative_improvement=min_relative_improvement,
        )
        adaptive = build_prioritized_candidate(
            baseline_model, training_experiences, validation_experiences,
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
            seed=seed, alpha=alpha, device=device,
            min_verified_examples=min_verified_examples,
            min_relative_improvement=min_relative_improvement,
        )
        uniform_test = evaluate_model(uniform.candidate_model, test_experiences, device=device)
        adaptive_test = evaluate_model(adaptive.candidate_model, test_experiences, device=device)
        uniform_gate = (
            evaluate_robustness(
                uniform, test_experiences, min_test_examples=min_test_examples,
                min_examples_per_action=min_examples_per_action,
                max_relative_regression=max_relative_regression, device=device,
            ) if uniform.decision.eligible_for_staging else None
        )
        adaptive_gate = (
            evaluate_robustness(
                adaptive, test_experiences, min_test_examples=min_test_examples,
                min_examples_per_action=min_examples_per_action,
                max_relative_regression=max_relative_regression, device=device,
            ) if adaptive.decision.eligible_for_staging else None
        )
        runs.append(AdaptiveComparisonRun(
            seed=seed,
            uniform_validation_mse=uniform.candidate_validation_mse,
            adaptive_validation_mse=adaptive.candidate_validation_mse,
            uniform_test_mse=uniform_test,
            adaptive_test_mse=adaptive_test,
            uniform_robustness=uniform_gate,
            adaptive_robustness=adaptive_gate,
        ))

    uniform_mean = statistics.fmean(run.uniform_test_mse for run in runs)
    adaptive_mean = statistics.fmean(run.adaptive_test_mse for run in runs)
    return AdaptiveComparisonReport(
        runs=tuple(runs),
        mean_uniform_test_mse=uniform_mean,
        mean_adaptive_test_mse=adaptive_mean,
        mean_test_mse_difference=adaptive_mean - uniform_mean,
        adaptive_lower_test_mse_runs=sum(
            run.adaptive_test_mse < run.uniform_test_mse for run in runs
        ),
        uniform_robustness_passes=sum(
            run.uniform_robustness is not None and run.uniform_robustness.passed
            for run in runs
        ),
        adaptive_robustness_passes=sum(
            run.adaptive_robustness is not None and run.adaptive_robustness.passed
            for run in runs
        ),
    )
