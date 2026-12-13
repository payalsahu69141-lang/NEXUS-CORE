"""Leakage-conscious persistence baseline for next-hour temperature forecasting.

This is an untrained reference baseline: the next-hour prediction is the
previous observed hour's temperature. It is not a learned NEXUS model.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import math

from .weather_dataset import WeatherDatasetSplits, WeatherStep


@dataclass(frozen=True)
class TemperaturePersistenceReport:
    evaluated_examples: int
    skipped_missing_history: int
    mean_absolute_error_c: float
    root_mean_squared_error_c: float


def evaluate_temperature_persistence(
    dataset: WeatherDatasetSplits,
) -> TemperaturePersistenceReport:
    """Evaluate next-hour persistence on test targets only.

    Historical context may come from earlier partitions, as it would in
    deployment. No validation/test target is used as a predictor for an
    earlier timestamp. Only exact one-hour predecessor observations qualify.
    """
    all_steps = dataset.training + dataset.validation + dataset.test
    history: dict[tuple[str, datetime], WeatherStep] = {}
    for step in all_steps:
        timestamp = datetime.fromisoformat(step.observed_at)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("weather step timestamps must be timezone-aware")
        key = (step.subject, timestamp)
        if key in history:
            raise ValueError("dataset contains duplicate subject/timestamp steps")
        history[key] = step

    absolute_errors: list[float] = []
    squared_errors: list[float] = []
    skipped = 0
    for target in dataset.test:
        target_time = datetime.fromisoformat(target.observed_at)
        previous = history.get((target.subject, target_time - timedelta(hours=1)))
        if previous is None or previous.temperature_2m is None or target.temperature_2m is None:
            skipped += 1
            continue
        error = float(target.temperature_2m) - float(previous.temperature_2m)
        if not math.isfinite(error):
            raise ValueError("temperature values must be finite")
        absolute_errors.append(abs(error))
        squared_errors.append(error * error)

    if not absolute_errors:
        raise ValueError("test split has no usable consecutive temperature pairs")
    return TemperaturePersistenceReport(
        evaluated_examples=len(absolute_errors),
        skipped_missing_history=skipped,
        mean_absolute_error_c=math.fsum(absolute_errors) / len(absolute_errors),
        root_mean_squared_error_c=math.sqrt(math.fsum(squared_errors) / len(squared_errors)),
    )
