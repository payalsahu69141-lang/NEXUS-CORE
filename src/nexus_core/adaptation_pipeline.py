"""Isolated candidate training and validation for controlled UEL adaptation.

The active model is never mutated or replaced by this module. A candidate is
trained on a deep copy, compared against a separate baseline snapshot, and
returned with an evidence-gate decision for human review.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Sequence

from .adaptation import CandidateDecision, evaluate_candidate
from .experience import Experience
from .model import UELTransitionModel
from .training import evaluate_model, train_model


@dataclass(frozen=True)
class CandidateBuildResult:
    candidate_model: UELTransitionModel
    decision: CandidateDecision
    baseline_validation_mse: float
    candidate_validation_mse: float
    training_loss_history: tuple[float, ...]
    training_examples: int
    validation_examples: int


def _validate_splits(
    training: Sequence[Experience], validation: Sequence[Experience]
) -> None:
    if not training or not validation:
        raise ValueError("training and validation experiences must both be non-empty")
    if any(not item.verified for item in (*training, *validation)):
        raise ValueError("candidate building accepts verified experiences only")
    train_episodes = {item.episode_id for item in training}
    validation_episodes = {item.episode_id for item in validation}
    overlap = train_episodes.intersection(validation_episodes)
    if overlap:
        raise ValueError("training and validation episode IDs must be disjoint")


def build_candidate(
    baseline_model: UELTransitionModel,
    training_experiences: Sequence[Experience],
    validation_experiences: Sequence[Experience],
    *,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 7,
    device: str = "cpu",
    min_verified_examples: int = 20,
    min_relative_improvement: float = 0.01,
) -> CandidateBuildResult:
    """Train an isolated candidate and evaluate it on disjoint held-out episodes.

    The caller supplies explicitly reviewed data splits. This function does
    not consume the review queue, mutate the baseline, promote, or deploy.
    """
    _validate_splits(training_experiences, validation_experiences)

    baseline_snapshot = deepcopy(baseline_model)
    candidate = deepcopy(baseline_model)

    baseline_mse = evaluate_model(
        baseline_snapshot, validation_experiences, device=device
    )
    history = train_model(
        candidate,
        training_experiences,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        device=device,
    )
    candidate_mse = evaluate_model(candidate, validation_experiences, device=device)

    decision = evaluate_candidate(
        baseline_validation_mse=baseline_mse,
        candidate_validation_mse=candidate_mse,
        verified_examples=len(validation_experiences),
        min_verified_examples=min_verified_examples,
        min_relative_improvement=min_relative_improvement,
    )
    return CandidateBuildResult(
        candidate_model=candidate,
        decision=decision,
        baseline_validation_mse=baseline_mse,
        candidate_validation_mse=candidate_mse,
        training_loss_history=tuple(history),
        training_examples=len(training_experiences),
        validation_examples=len(validation_experiences),
    )
