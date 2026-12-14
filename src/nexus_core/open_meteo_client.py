"""Bounded client for explicitly requested Open-Meteo historical archive data.

Network access occurs only when this function is called. The endpoint is fixed
to Open-Meteo's public archive API; callers cannot supply arbitrary URLs.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ARCHIVE_ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
MAX_DATE_SPAN_DAYS = 31
_HOURLY_VARIABLES = (
    "temperature_2m",
    "precipitation",
    "relative_humidity_2m",
)


@dataclass(frozen=True)
class OpenMeteoArchiveResponse:
    """Fetched JSON plus exact source URI and collection timestamp."""

    payload: str
    source_uri: str
    collected_at: str


def _date_value(value: str, field: str) -> date:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be YYYY-MM-DD text")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid YYYY-MM-DD date") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{field} must use exact YYYY-MM-DD format")
    return parsed


def fetch_open_meteo_archive(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    *,
    timeout_seconds: float = 15.0,
) -> OpenMeteoArchiveResponse:
    """Fetch at most 31 days of hourly history for one explicit coordinate.

    The request uses GMT timestamps, Celsius, and millimetres so the existing
    adapter receives stable units and an explicit UTC offset. This function
    does not review evidence, write files, or train any model.
    """
    if (
        isinstance(latitude, bool)
        or not isinstance(latitude, (int, float))
        or not math.isfinite(latitude)
        or not -90 <= latitude <= 90
    ):
        raise ValueError("latitude must be finite and between -90 and 90")
    if (
        isinstance(longitude, bool)
        or not isinstance(longitude, (int, float))
        or not math.isfinite(longitude)
        or not -180 <= longitude <= 180
    ):
        raise ValueError("longitude must be finite and between -180 and 180")
    start = _date_value(start_date, "start_date")
    end = _date_value(end_date, "end_date")
    if end < start:
        raise ValueError("end_date must not be earlier than start_date")
    if (end - start).days + 1 > MAX_DATE_SPAN_DAYS:
        raise ValueError(f"date range must not exceed {MAX_DATE_SPAN_DAYS} days")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or not 1 <= timeout_seconds <= 30
    ):
        raise ValueError("timeout_seconds must be between 1 and 30")

    params = {
        "latitude": f"{latitude:.6f}",
        "longitude": f"{longitude:.6f}",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(_HOURLY_VARIABLES),
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
        "timezone": "GMT",
    }
    source_uri = f"{ARCHIVE_ENDPOINT}?{urlencode(params)}"
    request = Request(
        source_uri,
        headers={
            "Accept": "application/json",
            "User-Agent": "NEXUS-CORE/0.1",
        },
    )
    try:
        with urlopen(request, timeout=float(timeout_seconds)) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise RuntimeError(f"Open-Meteo returned HTTP status {status}")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as exc:
        raise RuntimeError(f"Open-Meteo returned HTTP status {exc.code}") from exc
    except URLError as exc:
        raise RuntimeError("Open-Meteo request failed; check network and retry") from exc
    except TimeoutError as exc:
        raise RuntimeError("Open-Meteo request timed out") from exc

    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError(f"Open-Meteo response exceeds {MAX_RESPONSE_BYTES} byte limit")
    try:
        payload = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Open-Meteo response must be UTF-8 JSON") from exc
    try:
        document = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError("Open-Meteo returned invalid JSON") from exc
    if not isinstance(document, dict) or document.get("error") is True:
        reason = document.get("reason", "unsuccessful API response") if isinstance(document, dict) else "invalid response object"
        raise ValueError(f"Open-Meteo request was not successful: {reason}")
    hourly = document.get("hourly")
    if not isinstance(hourly, dict) or not isinstance(hourly.get("time"), list):
        raise ValueError("Open-Meteo response is missing hourly time data")
    if not any(isinstance(hourly.get(name), list) for name in _HOURLY_VARIABLES):
        raise ValueError("Open-Meteo response contains none of the requested variables")

    return OpenMeteoArchiveResponse(
        payload=payload,
        source_uri=source_uri,
        collected_at=datetime.now(timezone.utc).isoformat(),
    )
