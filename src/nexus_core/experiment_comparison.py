"""Descriptive comparison of completed experiment runs; never promotes models."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .experiment_registry import ExperimentRunRecord


@dataclass(frozen=True)
class RunMetricComparison:
    """One run's metric value and descriptive distance from the top value."""

    run_id: str
    value: float
    rank: int
    delta_from_best: float


@dataclass(frozen=True)
class ExperimentComparisonReport:
    """Comparable run metrics; the report is not a model-selection decision."""

    metric: str
    lower_is_better: bool
    dataset_fingerprint: str
    run_count: int
    best_metric_value: float
    best_run_ids: tuple[str, ...]
    comparisons: tuple[RunMetricComparison, ...]


def compare_experiment_runs(
    records: Sequence[ExperimentRunRecord],
    *,
    metric: str = "candidate_validation_mse",
    lower_is_better: bool = True,
) -> ExperimentComparisonReport:
    """Compare runs only when dataset and all episode splits are identical.

    Different seeds and training configurations are allowed. By default the
    validation metric is used. Selecting a test metric is permitted for
    explicitly requested analysis, but repeatedly comparing on a test set can
    overfit research decisions to that holdout. No model is loaded, selected,
    promoted, or deployed.
    """
    runs = tuple(records)
    if len(runs) < 2:
        raise ValueError("at least two experiment records are required")
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError("metric must be a non-empty string")
    if not isinstance(lower_is_better, bool):
        raise ValueError("lower_is_better must be boolean")

    run_ids = [record.run_id for record in runs]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("experiment records must have unique run IDs")

    fingerprint = runs[0].dataset_fingerprint
    splits = runs[0].episode_ids
    for record in runs[1:]:
        if record.dataset_fingerprint != fingerprint:
            raise ValueError("runs must use the same dataset fingerprint")
        if record.episode_ids != splits:
            raise ValueError("runs must use identical train/validation/test episode splits")

    values: list[tuple[str, float]] = []
    for record in runs:
        available = dict(record.metrics)
        if metric not in available:
            raise ValueError(f"run {record.run_id!r} is missing metric {metric!r}")
        value = float(available[metric])
        if not math.isfinite(value):
            raise ValueError(f"run {record.run_id!r} has a non-finite metric")
        values.append((record.run_id, value))

    ordered = sorted(values, key=lambda item: (
        item[1] if lower_is_better else -item[1], item[0]
    ))
    best_value = ordered[0][1]
    best_ids = tuple(sorted(
        run_id for run_id, value in values if value == best_value
    ))

    comparisons: list[RunMetricComparison] = []
    previous_key: float | None = None
    previous_rank = 0
    for index, (run_id, value) in enumerate(ordered, start=1):
        key = value if lower_is_better else -value
        if previous_key is None or key != previous_key:
            previous_rank = index
            previous_key = key
        delta = value - best_value if lower_is_better else best_value - value
        comparisons.append(RunMetricComparison(
            run_id=run_id,
            value=value,
            rank=previous_rank,
            delta_from_best=delta,
        ))

    return ExperimentComparisonReport(
        metric=metric,
        lower_is_better=lower_is_better,
        dataset_fingerprint=fingerprint,
        run_count=len(runs),
        best_metric_value=best_value,
        best_run_ids=best_ids,
        comparisons=tuple(comparisons),
    )
