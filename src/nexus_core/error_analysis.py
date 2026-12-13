"""Descriptive prediction-error analysis; this module never trains a model."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from .experience import Experience, STATE_DIM


@dataclass(frozen=True)
class ErrorMetrics:
    count: int
    mean_absolute_error: float
    root_mean_squared_error: float
    mean_signed_error: float
    max_absolute_error: float


@dataclass(frozen=True)
class PredictionErrorReport:
    overall: ErrorMetrics
    by_action: dict[str, ErrorMetrics]
    by_dimension: dict[str, ErrorMetrics]
    excluded_unverified: int


def _metrics(errors: list[float]) -> ErrorMetrics:
    if not errors:
        raise ValueError("cannot calculate metrics for an empty group")
    return ErrorMetrics(
        count=len(errors),
        mean_absolute_error=sum(abs(value) for value in errors) / len(errors),
        root_mean_squared_error=math.sqrt(
            sum(value * value for value in errors) / len(errors)
        ),
        mean_signed_error=sum(errors) / len(errors),
        max_absolute_error=max(abs(value) for value in errors),
    )


def analyze_prediction_errors(
    experiences: Iterable[Experience],
    *,
    verified_only: bool = True,
) -> PredictionErrorReport:
    """Summarize observed-minus-predicted residuals globally and by action.

    Errors are measured in the original state units (0..100). Unverified
    records are excluded by default. This is descriptive analysis, not a
    confidence interval, causal explanation, or parameter-update operation.
    """
    records = tuple(experiences)
    if not records:
        raise ValueError("at least one experience is required")
    excluded = sum(not item.verified for item in records) if verified_only else 0
    selected = tuple(item for item in records if item.verified or not verified_only)
    if not selected:
        raise ValueError("no eligible experiences remain after verification filtering")

    all_errors = [
        item.observed_state[index] - item.predicted_state[index]
        for item in selected
        for index in range(STATE_DIM)
    ]
    action_errors: dict[str, list[float]] = {}
    dimension_errors: dict[str, list[float]] = {
        "state_0": [], "state_1": [], "state_2": []
    }
    for item in selected:
        action_errors.setdefault(item.action, [])
        for index, (predicted, observed) in enumerate(
            zip(item.predicted_state, item.observed_state)
        ):
            error = observed - predicted
            action_errors[item.action].append(error)
            dimension_errors[f"state_{index}"].append(error)

    return PredictionErrorReport(
        overall=_metrics(all_errors),
        by_action={name: _metrics(values) for name, values in sorted(action_errors.items())},
        by_dimension={
            name: _metrics(values) for name, values in dimension_errors.items()
        },
        excluded_unverified=excluded,
    )
