"""Held-out robustness gate for an already validation-eligible candidate."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .adaptation_pipeline import CandidateBuildResult
from .experience import Experience
from .training import evaluate_model


@dataclass(frozen=True)
class ActionRobustness:
    examples: int
    baseline_mse: float
    candidate_mse: float
    relative_regression: float


@dataclass(frozen=True)
class RobustnessReport:
    passed: bool
    baseline_test_mse: float
    candidate_test_mse: float
    relative_regression: float
    per_action: dict[str, ActionRobustness]
    reason: str


def evaluate_robustness(
    candidate_result: CandidateBuildResult,
    test_experiences: Sequence[Experience],
    *,
    min_test_examples: int = 20,
    min_examples_per_action: int = 3,
    max_relative_regression: float = 0.05,
    device: str = "cpu",
) -> RobustnessReport:
    """Check the untouched test split overall and for every model action.

    Test episode IDs must not overlap candidate training/validation IDs.
    This gate reports evidence only; it cannot authorize promotion.
    """
    if not candidate_result.decision.eligible_for_staging:
        raise ValueError("candidate must first pass the validation gate")
    if not test_experiences:
        raise ValueError("test experiences must be non-empty")
    if any(not item.verified for item in test_experiences):
        raise ValueError("robustness evaluation accepts verified test experiences only")
    if min_test_examples < 1 or min_examples_per_action < 1:
        raise ValueError("minimum test counts must be positive")
    if not math.isfinite(max_relative_regression) or max_relative_regression < 0:
        raise ValueError("max_relative_regression must be finite and non-negative")

    test_ids = {item.episode_id for item in test_experiences}
    used_ids = candidate_result.training_episode_ids | candidate_result.validation_episode_ids
    if test_ids.intersection(used_ids):
        raise ValueError("test episode IDs must be disjoint from training and validation")

    baseline = candidate_result.baseline_model_snapshot
    candidate = candidate_result.candidate_model
    baseline_mse = evaluate_model(baseline, test_experiences, device=device)
    candidate_mse = evaluate_model(candidate, test_experiences, device=device)
    overall_regression = (candidate_mse - baseline_mse) / max(baseline_mse, 1e-12)

    per_action: dict[str, ActionRobustness] = {}
    insufficient: list[str] = []
    regressed: list[str] = []
    for action in baseline.action_vocabulary:
        records = tuple(item for item in test_experiences if item.action == action)
        if len(records) < min_examples_per_action:
            insufficient.append(action)
            continue
        base_score = evaluate_model(baseline, records, device=device)
        candidate_score = evaluate_model(candidate, records, device=device)
        regression = (candidate_score - base_score) / max(base_score, 1e-12)
        per_action[action] = ActionRobustness(
            examples=len(records),
            baseline_mse=base_score,
            candidate_mse=candidate_score,
            relative_regression=regression,
        )
        if regression > max_relative_regression:
            regressed.append(action)

    reasons = []
    if len(test_experiences) < min_test_examples:
        reasons.append("insufficient held-out test examples")
    if insufficient:
        reasons.append("insufficient per-action test coverage: " + ", ".join(insufficient))
    if overall_regression > max_relative_regression:
        reasons.append("overall test regression exceeds tolerance")
    if regressed:
        reasons.append("per-action regression exceeds tolerance: " + ", ".join(regressed))
    passed = not reasons
    return RobustnessReport(
        passed=passed,
        baseline_test_mse=baseline_mse,
        candidate_test_mse=candidate_mse,
        relative_regression=overall_regression,
        per_action=per_action,
        reason="robustness gate passed; human review still required" if passed else "; ".join(reasons),
    )
