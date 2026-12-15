"""Auditable diagnostics for weather location metadata and source comparisons.

These checks report metadata distance and numerical disagreement. They do not
verify source independence, establish ground truth, or accept evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Mapping

_EARTH_RADIUS_KM = 6371.0088


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number")
    return result


def _coordinate(latitude: object, longitude: object, prefix: str) -> tuple[float, float]:
    lat = _finite_number(latitude, f"{prefix}_latitude")
    lon = _finite_number(longitude, f"{prefix}_longitude")
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"{prefix}_latitude must be between -90 and 90")
    if not -180.0 <= lon <= 180.0:
        raise ValueError(f"{prefix}_longitude must be between -180 and 180")
    return lat, lon


@dataclass(frozen=True)
class WeatherLocationAssessment:
    requested_latitude: float
    requested_longitude: float
    returned_latitude: float
    returned_longitude: float
    distance_km: float
    within_tolerance: bool
    tolerance_km: float


def assess_weather_location(
    requested_latitude: float,
    requested_longitude: float,
    returned_latitude: float,
    returned_longitude: float,
    *,
    tolerance_km: float = 5.0,
) -> WeatherLocationAssessment:
    """Measure great-circle distance between requested and returned coordinates."""
    requested = _coordinate(requested_latitude, requested_longitude, "requested")
    returned = _coordinate(returned_latitude, returned_longitude, "returned")
    tolerance = _finite_number(tolerance_km, "tolerance_km")
    if tolerance < 0:
        raise ValueError("tolerance_km cannot be negative")

    lat1, lon1 = map(math.radians, requested)
    lat2, lon2 = map(math.radians, returned)
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = (
        math.sin(delta_lat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2.0) ** 2
    )
    haversine = min(1.0, max(0.0, haversine))
    distance = 2.0 * _EARTH_RADIUS_KM * math.asin(math.sqrt(haversine))
    return WeatherLocationAssessment(
        requested_latitude=requested[0],
        requested_longitude=requested[1],
        returned_latitude=returned[0],
        returned_longitude=returned[1],
        distance_km=distance,
        within_tolerance=distance <= tolerance,
        tolerance_km=tolerance,
    )


def _utc_hour(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("timestamps must be non-empty timezone-aware ISO-8601 strings")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("timestamps must be valid ISO-8601 strings") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamps must include a timezone")
    parsed = parsed.astimezone(timezone.utc)
    if parsed.minute or parsed.second or parsed.microsecond:
        raise ValueError("weather comparison timestamps must align to an exact hour")
    return parsed.isoformat()


def _series(values: Mapping[str, float], field: str) -> dict[str, float]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{field} must be a timestamp-to-number mapping")
    normalized: dict[str, float] = {}
    for timestamp, raw_value in values.items():
        key = _utc_hour(timestamp)
        if key in normalized:
            raise ValueError(f"{field} contains duplicate timestamps after UTC normalization")
        normalized[key] = _finite_number(raw_value, f"{field}[{timestamp!r}]")
    return normalized


@dataclass(frozen=True)
class WeatherSourceComparison:
    matched_timestamps: int
    primary_only_timestamps: int
    secondary_only_timestamps: int
    mean_absolute_difference: float | None
    maximum_absolute_difference: float | None
    within_tolerance_count: int
    tolerance: float


def compare_hourly_series(
    primary: Mapping[str, float],
    secondary: Mapping[str, float],
    *,
    tolerance: float,
) -> WeatherSourceComparison:
    """Compare overlapping hourly values without ranking or accepting sources.

    Callers must choose a variable-appropriate tolerance and assess whether
    sources are genuinely independent. This function cannot establish that.
    """
    limit = _finite_number(tolerance, "tolerance")
    if limit < 0:
        raise ValueError("tolerance cannot be negative")
    left = _series(primary, "primary")
    right = _series(secondary, "secondary")
    common = sorted(set(left) & set(right))
    differences = [abs(left[key] - right[key]) for key in common]
    return WeatherSourceComparison(
        matched_timestamps=len(common),
        primary_only_timestamps=len(set(left) - set(right)),
        secondary_only_timestamps=len(set(right) - set(left)),
        mean_absolute_difference=(
            sum(differences) / len(differences) if differences else None
        ),
        maximum_absolute_difference=max(differences) if differences else None,
        within_tolerance_count=sum(value <= limit for value in differences),
        tolerance=limit,
    )


@dataclass(frozen=True)
class WeatherSourceFreshness:
    """Timestamp freshness result; this does not validate the source's truth."""
    source_updated_at: str
    fetched_at: str
    age_seconds: float
    is_fresh: bool
    is_future_dated: bool
    max_age_seconds: float


def _aware_timestamp(value: object, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty timezone-aware ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc)


def assess_source_freshness(source_updated_at: str, fetched_at: str, *, max_age_seconds: float) -> WeatherSourceFreshness:
    """Flag stale/future source metadata relative to fetch time.

    source_updated_at must describe the actual data snapshot, not a catalogue
    listing timestamp. This check cannot establish data accuracy or suitability.
    """
    updated = _aware_timestamp(source_updated_at, "source_updated_at")
    fetched = _aware_timestamp(fetched_at, "fetched_at")
    limit = _finite_number(max_age_seconds, "max_age_seconds")
    if limit < 0:
        raise ValueError("max_age_seconds cannot be negative")
    age = (fetched - updated).total_seconds()
    future = age < 0
    return WeatherSourceFreshness(
        source_updated_at=updated.isoformat(), fetched_at=fetched.isoformat(),
        age_seconds=age, is_fresh=(not future and age <= limit),
        is_future_dated=future, max_age_seconds=limit,
    )
