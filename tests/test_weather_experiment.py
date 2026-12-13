from datetime import datetime, timedelta, timezone

import pytest

from nexus_core.evidence_ingestion import EvidenceRecord, EvidenceReview
from nexus_core.weather_experiment import run_weather_experiment


def _record(index, value=None):
    observed = (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)).isoformat()
    return EvidenceRecord(
        evidence_id=f"weather-{index}",
        subject="weather:grid:23,77",
        relation="temperature_2m",
        value=str(20 + index if value is None else value),
        unit="°C",
        source_name="Open-Meteo Historical Weather API",
        source_uri="https://archive-api.open-meteo.com/v1/archive?latitude=23&longitude=77",
        collected_at="2025-01-02T00:00:00+00:00",
        observed_at=observed,
        content_sha256=f"{index + 1:064x}",
    )


def _reviews(records):
    return [
        EvidenceReview(
            evidence_id=item.evidence_id,
            decision="accepted",
            reviewer="human-reviewer",
            reviewed_at="2025-01-03T00:00:00+00:00",
        )
        for item in records
    ]


def test_runner_composes_dataset_and_baseline_metrics():
    records = [_record(i) for i in range(10)]
    report = run_weather_experiment(records, _reviews(records))
    assert len(report.experiment_fingerprint) == 64
    assert report.imported_evidence_count == 10
    assert report.accepted_evidence_count == 10
    assert report.dataset_example_count == 10
    assert report.training_example_count + report.validation_example_count + report.test_example_count == 10
    assert report.baseline.evaluated_examples == report.test_example_count
    assert report.baseline.mean_absolute_error_c == pytest.approx(1.0)


def test_fingerprint_is_deterministic_and_changes_with_input():
    records = [_record(i) for i in range(10)]
    reviews = _reviews(records)
    first = run_weather_experiment(records, reviews)
    second = run_weather_experiment(records, reviews)
    changed = [_record(i, value=99 if i == 0 else None) for i in range(10)]
    third = run_weather_experiment(changed, reviews)
    assert first.experiment_fingerprint == second.experiment_fingerprint
    assert first.experiment_fingerprint != third.experiment_fingerprint


def test_runner_counts_latest_review_decision():
    records = [_record(i) for i in range(10)]
    reviews = _reviews(records)
    reviews.append(EvidenceReview(
        evidence_id=records[0].evidence_id,
        decision="rejected",
        reviewer="second-reviewer",
        reviewed_at="2025-01-04T00:00:00+00:00",
    ))
    report = run_weather_experiment(records, reviews)
    assert report.accepted_evidence_count == 9
    assert report.excluded_rejected == 1


def test_runner_rejects_wrong_record_types():
    with pytest.raises(TypeError, match="EvidenceRecord"):
        run_weather_experiment([object()], [])
