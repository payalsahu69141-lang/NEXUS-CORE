from datetime import datetime, timedelta, timezone

import pytest

from nexus_core.evidence_ingestion import EvidenceRecord, EvidenceReview
from nexus_core.weather_dataset import build_weather_dataset
from nexus_core.weather_baseline import evaluate_temperature_persistence


def _record(index, relation="temperature_2m", value="25.0", unit="°C"):
    observed = (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)).isoformat()
    return EvidenceRecord(
        evidence_id=f"e-{index}-{relation}",
        subject="weather:grid:23,77",
        relation=relation,
        value=value,
        unit=unit,
        source_name="Open-Meteo Historical Weather API",
        source_uri="https://archive-api.open-meteo.com/v1/archive?latitude=23&longitude=77",
        collected_at="2025-01-02T00:00:00+00:00",
        observed_at=observed,
        content_sha256="a" * 64,
    )


def _review(record):
    return EvidenceReview(
        evidence_id=record.evidence_id,
        decision="accepted",
        reviewer="human-reviewer",
        reviewed_at="2025-01-03T00:00:00+00:00",
    )


def test_persistence_baseline_evaluates_only_test_targets():
    records = [_record(i, value=str(20 + i)) for i in range(10)]
    dataset = build_weather_dataset(records, [_review(item) for item in records])
    report = evaluate_temperature_persistence(dataset)
    assert report.evaluated_examples == len(dataset.test)
    assert report.skipped_missing_history == 0
    assert report.mean_absolute_error_c == pytest.approx(1.0)
    assert report.root_mean_squared_error_c == pytest.approx(1.0)


def test_persistence_baseline_fails_when_test_history_is_missing():
    records = [_record(i, value=str(20 + i)) for i in range(10)]
    records[8] = _record(8, relation="precipitation", value="0", unit="mm")
    dataset = build_weather_dataset(records, [_review(item) for item in records])
    with pytest.raises(ValueError, match="no usable consecutive"):
        evaluate_temperature_persistence(dataset)
