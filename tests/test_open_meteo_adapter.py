import json

import pytest

from nexus_core.open_meteo_adapter import parse_open_meteo_hourly


SOURCE = "https://archive-api.open-meteo.com/v1/archive?latitude=23.2&longitude=77.4"
COLLECTED = "2026-12-13T12:00:00+05:30"


def sample():
    return {
        "latitude": 23.25,
        "longitude": 77.41,
        "hourly": {
            "time": ["2025-06-01T00:00+05:30", "2025-06-01T01:00+05:30"],
            "temperature_2m": [28.5, 27.9],
            "precipitation": [0.0, None],
            "relative_humidity_2m": [72, 75],
        },
        "hourly_units": {
            "temperature_2m": "°C",
            "precipitation": "mm",
            "relative_humidity_2m": "%",
        },
    }


def test_converts_hourly_values_with_grid_cell_and_provenance():
    records = parse_open_meteo_hourly(
        json.dumps(sample()), source_uri=SOURCE, collected_at=COLLECTED
    )
    assert len(records) == 5
    temperature = next(item for item in records if item.relation == "temperature_2m")
    assert temperature.subject == "weather:grid-cell:23.2500,77.4100"
    assert temperature.value == "28.5"
    assert temperature.unit == "°C"
    assert temperature.source_name == "Open-Meteo Historical Weather API"
    assert temperature.source_uri == SOURCE
    assert temperature.observed_at == "2025-06-01T00:00:00+05:30"


def test_skips_null_values_without_shifting_timestamps():
    records = parse_open_meteo_hourly(
        json.dumps(sample()), source_uri=SOURCE, collected_at=COLLECTED
    )
    rain = [item for item in records if item.relation == "precipitation"]
    assert len(rain) == 1
    assert rain[0].observed_at.startswith("2025-06-01T00:00")


def test_rejects_non_https_or_untrusted_source_host():
    with pytest.raises(ValueError, match="HTTPS Open-Meteo"):
        parse_open_meteo_hourly(
            json.dumps(sample()),
            source_uri="http://archive-api.open-meteo.com/v1/archive",
            collected_at=COLLECTED,
        )
    with pytest.raises(ValueError, match="HTTPS Open-Meteo"):
        parse_open_meteo_hourly(
            json.dumps(sample()),
            source_uri="https://example.com/data",
            collected_at=COLLECTED,
        )


def test_rejects_api_error_payload():
    with pytest.raises(ValueError, match="successful Open-Meteo"):
        parse_open_meteo_hourly(
            json.dumps({"error": True, "reason": "bad request"}),
            source_uri=SOURCE,
            collected_at=COLLECTED,
        )


def test_rejects_mismatched_hourly_arrays():
    document = sample()
    document["hourly"]["temperature_2m"] = [25.0]
    with pytest.raises(ValueError, match="match hourly.time"):
        parse_open_meteo_hourly(
            json.dumps(document), source_uri=SOURCE, collected_at=COLLECTED
        )


def test_rejects_non_finite_values():
    document = sample()
    document["hourly"]["temperature_2m"][0] = float("nan")
    with pytest.raises(ValueError, match="finite numbers"):
        parse_open_meteo_hourly(
            json.dumps(document), source_uri=SOURCE, collected_at=COLLECTED
        )


def test_rejects_timezone_naive_observation_times():
    document = sample()
    document["hourly"]["time"][0] = "2025-06-01T00:00"
    with pytest.raises(ValueError, match="timezone"):
        parse_open_meteo_hourly(
            json.dumps(document), source_uri=SOURCE, collected_at=COLLECTED
        )


def test_rejects_unsupported_or_empty_observations():
    document = sample()
    document["hourly"] = {"time": document["hourly"]["time"]}
    with pytest.raises(ValueError, match="no supported"):
        parse_open_meteo_hourly(
            json.dumps(document), source_uri=SOURCE, collected_at=COLLECTED
        )
