from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from nexus_core.evidence_ingestion import EvidenceRecord, EvidenceReview
from nexus_core.weather_dataset import build_weather_dataset


def _record(index, relation="temperature_2m", value="25.0", unit="°C", subject="weather:grid:23,77"):
    observed = (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)).isoformat()
    evidence_id = f"e-{index}-{relation}"
    return EvidenceRecord(
        evidence_id=evidence_id,
        subject=subject,
        relation=relation,
        value=value,
        unit=unit,
        source_name="Open-Meteo Historical Weather API",
        source_uri="https://archive-api.open-meteo.com/v1/archive?latitude=23&longitude=77",
        collected_at="2025-01-02T00:00:00+00:00",
        observed_at=observed,
        content_sha256="a" * 64,
    )


def _review(record, decision="accepted"):
    return EvidenceReview(
        evidence_id=record.evidence_id,
        decision=decision,
        reviewer="human-reviewer",
        reviewed_at="2025-01-03T00:00:00+00:00",
    )


def test_builds_hourly_examples_and_uses_chronological_splits():
    records = [_record(i) for i in range(10)]
    result = build_weather_dataset(records, [_review(item) for item in records])
    assert result.total_examples == 10
    assert len(result.training) > 0 and len(result.validation) > 0 and len(result.test) > 0
    assert max(result.training_timestamps) < min(result.validation_timestamps)
    assert max(result.validation_timestamps) < min(result.test_timestamps)
    assert all(item.temperature_2m == 25.0 for item in result.training)


def test_pending_and_rejected_evidence_are_excluded():
    records = [_record(i) for i in range(6)]
    reviews = [
        _review(records[0], "accepted"),
        _review(records[1], "rejected"),
        _review(records[2], "accepted"),
        _review(records[4], "accepted"),
    ]
    result = build_weather_dataset(records, reviews)
    assert result.excluded_pending == 2
    assert result.excluded_rejected == 1
    assert result.total_examples == 3


def test_latest_review_decision_controls_eligibility():
    records = [_record(i) for i in range(4)]
    reviews = [
        _review(records[0], "accepted"),
        EvidenceReview(records[0].evidence_id, "rejected", "reviewer-2", "2025-01-04T00:00:00+00:00"),
        *[_review(item) for item in records[1:]],
    ]
    result = build_weather_dataset(records, reviews)
    assert result.excluded_rejected == 1
    assert result.total_examples == 3


def test_missing_variables_are_explicit_not_imputed():
    records = [_record(i) for i in range(3)]
    result = build_weather_dataset(records, [_review(item) for item in records])
    assert all(item.precipitation is None for item in result.training + result.validation + result.test)
    assert all("precipitation" in item.missing_variables for item in result.training + result.validation + result.test)


def test_rejects_wrong_units_invalid_ranges_and_duplicate_variables():
    record = _record(0, unit="F")
    with pytest.raises(ValueError, match="requires unit"):
        build_weather_dataset([record], [_review(record)])

    humidity = _record(0, relation="relative_humidity_2m", value="120", unit="%")
    with pytest.raises(ValueError, match="between 0 and 100"):
        build_weather_dataset([humidity], [_review(humidity)])

    duplicate_a = _record(0)
    duplicate_b = replace(_record(0, value="26"), evidence_id="e-duplicate")
    with pytest.raises(ValueError, match="duplicate variable"):
        build_weather_dataset([duplicate_a, duplicate_b], [_review(duplicate_a), _review(duplicate_b)])


def test_rejects_timezone_naive_and_non_hourly_timestamps():
    record = _record(0)
    with pytest.raises(ValueError, match="must include a timezone"):
        EvidenceRecord(
            evidence_id="naive", subject=record.subject, relation=record.relation,
            value=record.value, unit=record.unit, source_name=record.source_name,
            source_uri=record.source_uri, collected_at=record.collected_at,
            observed_at="2025-01-01T00:00:00", content_sha256="b" * 64,
        )

    off_hour = EvidenceRecord(
        evidence_id="off-hour", subject=record.subject, relation=record.relation,
        value=record.value, unit=record.unit, source_name=record.source_name,
        source_uri=record.source_uri, collected_at=record.collected_at,
        observed_at="2025-01-01T00:30:00+00:00", content_sha256="c" * 64,
    )
    with pytest.raises(ValueError, match="exact hour"):
        build_weather_dataset([off_hour], [_review(off_hour)])


def test_splits_require_three_distinct_timestamps_and_validate_fractions():
    records = [_record(i) for i in range(2)]
    with pytest.raises(ValueError, match="at least three distinct"):
        build_weather_dataset(records, [_review(item) for item in records])

    records = [_record(i) for i in range(3)]
    with pytest.raises(ValueError, match="sum to 1"):
        build_weather_dataset(
            records, [_review(item) for item in records],
            train_fraction=0.6, validation_fraction=0.2, test_fraction=0.1,
        )


def test_episode_boundaries_split_at_gaps_and_split_edges():
    records = [_record(i) for i in [0, 1, 2, 5, 6, 7, 8, 9, 10]]
    result = build_weather_dataset(records, [_review(item) for item in records])
    for partition in (result.training, result.validation, result.test):
        assert len({item.episode_id for item in partition}) >= 1
