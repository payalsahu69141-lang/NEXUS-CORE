import io
import json
from urllib.parse import parse_qs, urlparse
from urllib.error import URLError

import pytest

from nexus_core import open_meteo_client as client


class FakeResponse:
    status = 200

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, limit):
        return self.payload[:limit]


def _payload():
    return json.dumps({
        "latitude": 23.25,
        "longitude": 77.41,
        "utc_offset_seconds": 0,
        "timezone": "GMT",
        "hourly_units": {
            "temperature_2m": "°C",
            "precipitation": "mm",
            "relative_humidity_2m": "%",
        },
        "hourly": {
            "time": ["2025-01-01T00:00"],
            "temperature_2m": [20.0],
            "precipitation": [0.0],
            "relative_humidity_2m": [50.0],
        },
    }).encode()


def test_fetch_uses_fixed_endpoint_bounded_query_and_explicit_gmt(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["timeout"] = timeout
        seen["headers"] = dict(request.header_items())
        return FakeResponse(_payload())

    monkeypatch.setattr(client, "urlopen", fake_urlopen)
    result = client.fetch_open_meteo_archive(
        23.25, 77.41, "2025-01-01", "2025-01-02"
    )

    parsed = urlparse(seen["url"])
    query = parse_qs(parsed.query)
    assert parsed.scheme == "https"
    assert parsed.hostname == "archive-api.open-meteo.com"
    assert query["timezone"] == ["GMT"]
    assert query["temperature_unit"] == ["celsius"]
    assert query["precipitation_unit"] == ["mm"]
    assert query["hourly"] == [
        ["temperature_2m,precipitation,relative_humidity_2m"]
    ]
    assert seen["timeout"] == 15.0
    assert result.payload == _payload().decode()
    assert result.source_uri == seen["url"]
    assert result.collected_at.endswith("+00:00")


@pytest.mark.parametrize(
    "args",
    [
        (91, 0, "2025-01-01", "2025-01-01"),
        (0, 181, "2025-01-01", "2025-01-01"),
        (float("nan"), 0, "2025-01-01", "2025-01-01"),
        (0, 0, "2025-01-02", "2025-01-01"),
        (0, 0, "2025-01-01", "2025-02-01"),
    ],
)
def test_fetch_rejects_invalid_coordinates_and_date_ranges(args):
    with pytest.raises(ValueError):
        client.fetch_open_meteo_archive(*args)


def test_fetch_rejects_invalid_timeout():
    with pytest.raises(ValueError, match="timeout_seconds"):
        client.fetch_open_meteo_archive(
            0, 0, "2025-01-01", "2025-01-01", timeout_seconds=0
        )


def test_fetch_enforces_response_size_limit(monkeypatch):
    monkeypatch.setattr(
        client,
        "urlopen",
        lambda request, timeout: FakeResponse(b"x" * (client.MAX_RESPONSE_BYTES + 1)),
    )
    with pytest.raises(ValueError, match="byte limit"):
        client.fetch_open_meteo_archive(0, 0, "2025-01-01", "2025-01-01")


def test_fetch_surfaces_network_failure_without_arbitrary_retry(monkeypatch):
    def fail(request, timeout):
        raise URLError("offline")

    monkeypatch.setattr(client, "urlopen", fail)
    with pytest.raises(RuntimeError, match="network"):
        client.fetch_open_meteo_archive(0, 0, "2025-01-01", "2025-01-01")


def test_fetch_rejects_api_error_payload(monkeypatch):
    payload = json.dumps({"error": True, "reason": "bad request"}).encode()
    monkeypatch.setattr(client, "urlopen", lambda request, timeout: FakeResponse(payload))
    with pytest.raises(ValueError, match="bad request"):
        client.fetch_open_meteo_archive(0, 0, "2025-01-01", "2025-01-01")
