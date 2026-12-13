"""Chronological, review-gated weather dataset construction.

This module creates typed dataset examples only. It does not fetch data,
impute missing observations, train models, or claim observations are ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from typing import Iterable, Sequence

from .evidence_ingestion import EvidenceRecord, EvidenceReview

_VARIABLE_UNITS = {
    "temperature_2m": "°C",
    "precipitation": "mm",
    "relative_humidity_2m": "%",
}
_VARIABLES = tuple(_VARIABLE_UNITS)


@dataclass(frozen=True)
class WeatherStep:
    """One grid-cell/hour example with explicit missingness and provenance."""

    subject: str
    observed_at: str
    temperature_2m: float | None
    precipitation: float | None
    relative_humidity_2m: float | None
    missing_variables: tuple[str, ...]
    source_evidence_ids: tuple[str, ...]
    episode_id: str


@dataclass(frozen=True)
class WeatherDatasetSplits:
    """Chronological partitions; each timestamp belongs to exactly one split."""

    training: tuple[WeatherStep, ...]
    validation: tuple[WeatherStep, ...]
    test: tuple[WeatherStep, ...]
    training_timestamps: tuple[str, ...]
    validation_timestamps: tuple[str, ...]
    test_timestamps: tuple[str, ...]
    excluded_pending: int
    excluded_rejected: int
    excluded_unsupported: int

    @property
    def total_examples(self) -> int:
        return len(self.training) + len(self.validation) + len(self.test)


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as exc:
        raise ValueError("observed_at must be a valid timezone-aware ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("observed_at must include a timezone")
    parsed = parsed.astimezone(timezone.utc)
    if parsed.minute or parsed.second or parsed.microsecond:
        raise ValueError("weather observations must be aligned to an exact hour")
    return parsed


def _number(value: str, relation: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{relation} value must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{relation} value must be finite")
    if relation == "relative_humidity_2m" and not 0.0 <= result <= 100.0:
        raise ValueError("relative_humidity_2m must be between 0 and 100 percent")
    if relation == "precipitation" and result < 0.0:
        raise ValueError("precipitation cannot be negative")
    return result


def _partition_counts(count: int, train: float, validation: float, test: float) -> tuple[int, int, int]:
    fractions = (train, validation, test)
    if any(not math.isfinite(x) or x <= 0 for x in fractions):
        raise ValueError("split fractions must be finite and positive")
    if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("split fractions must sum to 1")
    if count < 3:
        raise ValueError("at least three distinct hourly timestamps are required")
    train_count = max(1, round(count * train))
    validation_count = max(1, round(count * validation))
    while train_count + validation_count >= count:
        if train_count >= validation_count and train_count > 1:
            train_count -= 1
        elif validation_count > 1:
            validation_count -= 1
        else:
            raise ValueError("not enough timestamps for three non-empty splits")
    return train_count, validation_count, count - train_count - validation_count


def build_weather_dataset(
    records: Sequence[EvidenceRecord],
    reviews: Iterable[EvidenceReview],
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> WeatherDatasetSplits:
    """Build reviewed hourly examples and split by chronological time boundaries.

    The latest review event for each evidence ID controls eligibility. Pending
    and rejected observations are excluded. Unsupported relations are counted
    and skipped. Missing variables remain None and are listed explicitly.
    """
    latest: dict[str, EvidenceReview] = {}
    for review in reviews:
        if not isinstance(review, EvidenceReview):
            raise TypeError("reviews must contain EvidenceReview instances")
        latest[review.evidence_id] = review

    grouped: dict[tuple[str, datetime], dict[str, tuple[float, str]]] = {}
    excluded_pending = excluded_rejected = excluded_unsupported = 0
    seen_ids: set[str] = set()

    for record in records:
        if not isinstance(record, EvidenceRecord):
            raise TypeError("records must contain EvidenceRecord instances")
        if record.evidence_id in seen_ids:
            raise ValueError("evidence IDs must be unique")
        seen_ids.add(record.evidence_id)

        if record.relation not in _VARIABLE_UNITS:
            excluded_unsupported += 1
            continue
        review = latest.get(record.evidence_id)
        if review is None:
            excluded_pending += 1
            continue
        if review.decision != "accepted":
            excluded_rejected += 1
            continue
        expected_unit = _VARIABLE_UNITS[record.relation]
        if record.unit != expected_unit:
            raise ValueError(
                f"{record.relation} requires unit {expected_unit!r}; got {record.unit!r}"
            )
        if record.observed_at is None:
            raise ValueError("accepted weather evidence must include observed_at")
        timestamp = _parse_time(record.observed_at)
        value = _number(record.value, record.relation)
        key = (record.subject, timestamp)
        values = grouped.setdefault(key, {})
        if record.relation in values:
            raise ValueError("duplicate variable for the same weather grid cell and hour")
        values[record.relation] = (value, record.evidence_id)

    if not grouped:
        raise ValueError("no accepted supported weather observations are available")

    timestamps = sorted({timestamp for _, timestamp in grouped})
    train_count, validation_count, test_count = _partition_counts(
        len(timestamps), train_fraction, validation_fraction, test_fraction
    )
    train_end = train_count
    validation_end = train_count + validation_count
    timestamp_groups = (
        ("training", timestamps[:train_end]),
        ("validation", timestamps[train_end:validation_end]),
        ("test", timestamps[validation_end:]),
    )
    split_lookup = {
        timestamp: name
        for name, split_times in timestamp_groups
        for timestamp in split_times
    }

    output: dict[str, list[WeatherStep]] = {
        "training": [], "validation": [], "test": []
    }
    episode_counters: dict[tuple[str, str], int] = {}
    previous: dict[tuple[str, str], datetime] = {}

    for (subject, timestamp), values in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        split_name = split_lookup[timestamp]
        key = (split_name, subject)
        if key not in previous or timestamp - previous[key] != timedelta(hours=1):
            episode_counters[key] = episode_counters.get(key, -1) + 1
        previous[key] = timestamp
        missing = tuple(variable for variable in _VARIABLES if variable not in values)
        output[split_name].append(WeatherStep(
            subject=subject,
            observed_at=timestamp.isoformat(),
            temperature_2m=values.get("temperature_2m", (None, ""))[0],
            precipitation=values.get("precipitation", (None, ""))[0],
            relative_humidity_2m=values.get("relative_humidity_2m", (None, ""))[0],
            missing_variables=missing,
            source_evidence_ids=tuple(values[name][1] for name in _VARIABLES if name in values),
            episode_id=f"{subject}:{split_name}:{episode_counters[key]}",
        ))

    def times_for(name: str) -> tuple[str, ...]:
        # WeatherStep stores canonical ISO-8601 strings, not datetime objects.
        return tuple(dict.fromkeys(step.observed_at for step in output[name]))

    return WeatherDatasetSplits(
        training=tuple(output["training"]),
        validation=tuple(output["validation"]),
        test=tuple(output["test"]),
        training_timestamps=times_for("training"),
        validation_timestamps=times_for("validation"),
        test_timestamps=times_for("test"),
        excluded_pending=excluded_pending,
        excluded_rejected=excluded_rejected,
        excluded_unsupported=excluded_unsupported,
    )
