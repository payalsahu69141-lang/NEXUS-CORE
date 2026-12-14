"""Strict adapter for Open-Meteo historical hourly weather JSON.

This module transforms a caller-supplied API response into pending evidence.
It performs no network requests and does not claim reanalysis values are
ground-truth weather-station measurements.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from urllib.parse import urlparse

from .evidence_ingestion import EvidenceRecord, parse_jsonl

_VARIABLES = {
    "temperature_2m": "temperature_2m",
    "precipitation": "precipitation",
    "relative_humidity_2m": "relative_humidity_2m",
}


def _aware_observation_time(value: object, utc_offset_seconds: object) -> str:
    """Normalize an API timestamp, applying only the offset supplied by its response."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("hourly.time entries must be non-empty ISO-8601 timestamps")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("hourly.time entries must be valid ISO-8601 timestamps") from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        if (
            isinstance(utc_offset_seconds, bool)
            or not isinstance(utc_offset_seconds, int)
            or not -86399 <= utc_offset_seconds <= 86399
        ):
            raise ValueError(
                "timezone-naive hourly.time requires a valid utc_offset_seconds "
                "from the Open-Meteo response"
            )
        parsed = parsed.replace(
            tzinfo=timezone(timedelta(seconds=utc_offset_seconds))
        )
    return parsed.isoformat()


def parse_open_meteo_hourly(
    payload: str,
    *,
    source_uri: str,
    collected_at: str,
) -> tuple[EvidenceRecord, ...]:
    """Convert selected Open-Meteo hourly values into provenance-bearing records.

    Supported variables are temperature_2m, precipitation, and
    relative_humidity_2m. Null observations are skipped. Timestamps that
    already include an offset retain it; naive API timestamps require the
    response's explicit utc_offset_seconds field.
    """
    if not isinstance(payload, str):
        raise TypeError("payload must be JSON text")
    parsed_uri = urlparse(source_uri)
    if parsed_uri.scheme != "https" or parsed_uri.hostname != "archive-api.open-meteo.com":
        raise ValueError("source_uri must be an HTTPS Open-Meteo archive API URL")

    try:
        document = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError("payload must be valid Open-Meteo JSON") from exc
    if not isinstance(document, dict) or document.get("error") is True:
        raise ValueError("payload is not a successful Open-Meteo response")

    latitude = document.get("latitude")
    longitude = document.get("longitude")
    if (
        isinstance(latitude, bool) or not isinstance(latitude, (int, float))
        or not math.isfinite(latitude)
        or isinstance(longitude, bool) or not isinstance(longitude, (int, float))
        or not math.isfinite(longitude)
    ):
        raise ValueError("response must contain finite grid-cell latitude and longitude")

    hourly = document.get("hourly")
    units = document.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise ValueError("response must contain hourly and hourly_units objects")
    times = hourly.get("time")
    if not isinstance(times, list) or not times:
        raise ValueError("hourly.time must be a non-empty array")

    utc_offset_seconds = document.get("utc_offset_seconds")
    subject = f"weather:grid-cell:{latitude:.4f},{longitude:.4f}"
    rows: list[dict[str, str]] = []
    for variable, relation in _VARIABLES.items():
        if variable not in hourly:
            continue
        values = hourly[variable]
        if not isinstance(values, list) or len(values) != len(times):
            raise ValueError(f"hourly.{variable} must match hourly.time length")
        unit = units.get(variable)
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError(f"hourly_units.{variable} must be a non-empty string")
        for observed_at, value in zip(times, values):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"hourly.{variable} values must be finite numbers or null")
            rows.append({
                "subject": subject,
                "relation": relation,
                "value": str(value),
                "unit": unit,
                "source_name": "Open-Meteo Historical Weather API",
                "source_uri": source_uri,
                "collected_at": collected_at,
                "observed_at": _aware_observation_time(observed_at, utc_offset_seconds),
            })

    if not rows:
        raise ValueError("response contains no supported non-null hourly observations")
    return parse_jsonl("\n".join(json.dumps(row, separators=(",", ":")) for row in rows))
