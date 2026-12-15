import pytest

from nexus_core.weather_quality import (
    assess_weather_location,
    compare_hourly_series,
)


def test_location_assessment_measures_grid_cell_offset():
    result = assess_weather_location(
        23.2599, 77.4126, 23.2337, 77.4528, tolerance_km=5.2
    )
    assert 5.0 < result.distance_km < 5.2
    assert result.within_tolerance is True
    assert result.tolerance_km == 5.2


def test_exact_location_has_zero_distance():
    result = assess_weather_location(0, 0, 0, 0)
    assert result.distance_km == 0
    assert result.within_tolerance is True


@pytest.mark.parametrize(
    "coordinates",
    [
        (91, 0, 0, 0),
        (0, 181, 0, 0),
        (0, 0, -91, 0),
        (0, 0, 0, -181),
        (True, 0, 0, 0),
        (0, float("nan"), 0, 0),
    ],
)
def test_location_rejects_invalid_coordinates(coordinates):
    with pytest.raises(ValueError):
        assess_weather_location(*coordinates)


def test_location_rejects_negative_tolerance():
    with pytest.raises(ValueError, match="cannot be negative"):
        assess_weather_location(0, 0, 0, 0, tolerance_km=-1)


def test_source_comparison_reports_overlap_and_differences():
    result = compare_hourly_series(
        {
            "2026-12-08T00:00:00Z": 20.0,
            "2026-12-08T01:00:00Z": 21.0,
            "2026-12-08T02:00:00Z": 22.0,
        },
        {
            "2026-12-08T05:30:00+05:30": 20.5,
            "2026-12-08T01:00:00Z": 21.1,
            "2026-12-08T03:00:00Z": 23.0,
        },
        tolerance=0.2,
    )
    assert result.matched_timestamps == 2
    assert result.primary_only_timestamps == 1
    assert result.secondary_only_timestamps == 1
    assert result.mean_absolute_difference == pytest.approx(0.3)
    assert result.maximum_absolute_difference == pytest.approx(0.5)
    assert result.within_tolerance_count == 1


def test_source_comparison_with_no_overlap_has_no_error_metrics():
    result = compare_hourly_series(
        {"2026-12-08T00:00:00Z": 20},
        {"2026-12-09T00:00:00Z": 21},
        tolerance=1,
    )
    assert result.matched_timestamps == 0
    assert result.mean_absolute_difference is None
    assert result.maximum_absolute_difference is None


@pytest.mark.parametrize(
    "series",
    [
        {"2026-12-08T00:00:00": 20},
        {"2026-12-08T00:30:00Z": 20},
        {"2026-12-08T00:00:00Z": float("inf")},
        {"2026-12-08T00:00:00Z": True},
    ],
)
def test_source_comparison_rejects_invalid_series_values(series):
    with pytest.raises(ValueError):
        compare_hourly_series(series, {}, tolerance=1)


def test_source_comparison_rejects_duplicate_instants_after_utc_conversion():
    series = {
        "2026-12-08T00:00:00Z": 20,
        "2026-12-08T05:30:00+05:30": 21,
    }
    with pytest.raises(ValueError, match="duplicate timestamps"):
        compare_hourly_series(series, {}, tolerance=1)


def test_source_comparison_rejects_negative_tolerance():
    with pytest.raises(ValueError, match="cannot be negative"):
        compare_hourly_series({}, {}, tolerance=-0.1)


from nexus_core.weather_quality import assess_source_freshness


def test_freshness_accepts_recent_snapshot_with_timezone_normalization():
    result = assess_source_freshness("2026-12-15T10:00:00+05:30", "2026-12-15T05:00:00Z", max_age_seconds=3600)
    assert result.age_seconds == 1800
    assert result.is_fresh is True
    assert result.is_future_dated is False


def test_freshness_flags_stale_snapshot():
    result = assess_source_freshness("2026-12-14T00:00:00Z", "2026-12-15T00:00:00Z", max_age_seconds=3600)
    assert result.age_seconds == 86400
    assert result.is_fresh is False
    assert result.is_future_dated is False


def test_freshness_flags_source_timestamp_after_fetch_time():
    result = assess_source_freshness("2026-12-15T01:00:00Z", "2026-12-15T00:00:00Z", max_age_seconds=3600)
    assert result.is_fresh is False
    assert result.is_future_dated is True
    assert result.age_seconds == -3600


@pytest.mark.parametrize("source_updated_at,fetched_at", [
    ("2026-12-15T00:00:00", "2026-12-15T01:00:00Z"),
    ("not-a-date", "2026-12-15T01:00:00Z"),
    ("2026-12-15T00:00:00Z", "2026-12-15T01:00:00"),
])
def test_freshness_rejects_invalid_or_timezone_naive_timestamps(source_updated_at, fetched_at):
    with pytest.raises(ValueError):
        assess_source_freshness(source_updated_at, fetched_at, max_age_seconds=3600)


@pytest.mark.parametrize("limit", [-1, float("nan"), float("inf"), True])
def test_freshness_rejects_invalid_age_threshold(limit):
    with pytest.raises(ValueError):
        assess_source_freshness("2026-12-15T00:00:00Z", "2026-12-15T01:00:00Z", max_age_seconds=limit)
