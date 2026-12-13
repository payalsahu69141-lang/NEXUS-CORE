"""Evidence-gated model candidate review.

This module never mutates model parameters or deploys a candidate. It evaluates
whether a separately trained candidate is eligible for staging.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CandidateDecision:
    eligible_for_staging: bool
    baseline_validation_mse: float
    candidate_validation_mse: float
    relative_improvement: float
    verified_examples: int
    reason: str


def evaluate_candidate(
    *,
    baseline_validation_mse: float,
    candidate_validation_mse: float,
    verified_examples: int,
    min_verified_examples: int = 20,
    min_relative_improvement: float = 0.01,
) -> CandidateDecision:
    """Apply a conservative validation-only gate; lower MSE is better."""
    values = (baseline_validation_mse, candidate_validation_mse, min_relative_improvement)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("metrics and thresholds must be finite")
    if baseline_validation_mse <= 0 or candidate_validation_mse < 0:
        raise ValueError("MSE values must be non-negative and baseline must be positive")
    if verified_examples < 0 or min_verified_examples < 1:
        raise ValueError("invalid verified-example count")
    if not 0 <= min_relative_improvement < 1:
        raise ValueError("min_relative_improvement must be in [0, 1)")

    improvement = (
        baseline_validation_mse - candidate_validation_mse
    ) / baseline_validation_mse

    if verified_examples < min_verified_examples:
        eligible, reason = False, "insufficient verified validation examples"
    elif improvement < min_relative_improvement:
        eligible, reason = False, "candidate did not meet the improvement threshold"
    else:
        eligible, reason = True, "candidate passed validation gate; staging review required"

    return CandidateDecision(
        eligible_for_staging=eligible,
        baseline_validation_mse=baseline_validation_mse,
        candidate_validation_mse=candidate_validation_mse,
        relative_improvement=improvement,
        verified_examples=verified_examples,
        reason=reason,
    )


def authorize_promotion(decision: CandidateDecision, *, human_approved: bool) -> bool:
    """Return true only after both the validation gate and explicit approval."""
    return bool(decision.eligible_for_staging and human_approved)
