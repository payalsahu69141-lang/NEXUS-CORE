"""Descriptive stability analytics for repeated experiment runs."""
from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Sequence

from .experiment_registry import ExperimentRunRecord


@dataclass(frozen=True)
class SeedMetricSummary:
    """Descriptive metric distribution across comparable random seeds."""

    metric: str
    run_count: int
    seeds: tuple[int, ...]
    run_ids: tuple[str, ...]
    mean: float
    median: float
    population_stddev: float
    minimum: float
    maximum: float
    value_range: float


def summarize_seed_stability(
    records: Sequence[ExperimentRunRecord],
    *,
    metric: str = "candidate_validation_mse",
) -> SeedMetricSummary:
    """Summarize a metric across runs differing only by random seed.

    Dataset fingerprint, episode partitions, and every recorded config field
    other than "seed" must match. The output is descriptive: it does not
    establish statistical significance, select a model, or promote a candidate.
    """
    runs = tuple(records)
    if len(runs) < 2:
        raise ValueError("at least two experiment records are required")
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError("metric must be a non-empty string")

    run_ids = tuple(record.run_id for record in runs)
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("experiment records must have unique run IDs")

    first = runs[0]
    reference_config = tuple(
        (key, value) for key, value in first.config if key != "seed"
    )
    seeds: list[int] = []
    values: list[float] = []
    for record in runs:
        if record.dataset_fingerprint != first.dataset_fingerprint:
            raise ValueError("runs must use the same dataset fingerprint")
        if record.episode_ids != first.episode_ids:
            raise ValueError("runs must use identical train/validation/test episode splits")
        config = tuple((key, value) for key, value in record.config if key != "seed")
        if config != reference_config:
            raise ValueError("runs must have identical config apart from seed")
        if metric not in dict(record.metrics):
            raise ValueError(f"run {record.run_id!r} is missing metric {metric!r}")
        value = float(dict(record.metrics)[metric])
        if not math.isfinite(value):
            raise ValueError(f"run {record.run_id!r} has a non-finite metric")
        seeds.append(record.seed)
        values.append(value)

    if len(set(seeds)) != len(seeds):
        raise ValueError("each run must use a unique random seed")

    return SeedMetricSummary(
        metric=metric,
        run_count=len(runs),
        seeds=tuple(seeds),
        run_ids=run_ids,
        mean=statistics.fmean(values),
        median=statistics.median(values),
        population_stddev=statistics.pstdev(values),
        minimum=min(values),
        maximum=max(values),
        value_range=max(values) - min(values),
    )
