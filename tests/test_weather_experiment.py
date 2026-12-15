from datetime import datetime, timedelta, timezone
import json

import pytest

from nexus_core.evidence_ingestion import EvidenceReview, parse_jsonl
from nexus_core.weather_experiment import run_weather_experiment


def _record(index, value=None):
    observed = (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)).isoformat()
    row = {
        "evidence_id": f"weather-{index}",
        "subject": "weather:grid:23,77",
        "relation": "temperature_2m",
        "value": str(20 + index if value is None else value),
        "unit": "°C",
        "source_name": "Open-Meteo Historical Weather API",
        "source_uri": "https://archive-api.open-meteo.com/v1/archive?latitude=23&longitude=77",
        "collected_at": "2025-01-02T00:00:00+00:00",
        "observed_at": observed,
    }
    return parse_jsonl(json.dumps(row))[0]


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


def test_runner_composes_verified_dataset_and_baseline_metrics():
    records = [_record(i) for i in range(10)]
    report = run_weather_experiment(records, _reviews(records))
    assert len(report.experiment_fingerprint) == 64
    assert report.imported_evidence_count == 10
    assert report.accepted_evidence_count == 10
    assert report.dataset_example_count == 10
    assert report.provenance_verified_hash_count == 10
    assert report.provenance_hash_mismatch_count == 0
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


def test_runner_counts_latest_review_decision_by_review_time():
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


def test_runner_uses_review_time_even_if_events_are_reversed():
    records = [_record(i) for i in range(10)]
    reviews = _reviews(records)
    for record in records:
        reviews.append(EvidenceReview(
            evidence_id=record.evidence_id,
            decision="rejected",
            reviewer="later-reviewer",
            reviewed_at="2025-01-04T00:00:00+00:00",
        ))
    report = run_weather_experiment(records, list(reversed(reviews)))
    assert report.accepted_evidence_count == 0
    assert report.excluded_rejected == 10


def test_runner_rejects_tampered_content_hash():
    from dataclasses import replace
    records = [_record(i) for i in range(10)]
    records[0] = replace(records[0], value="999")
    with pytest.raises(ValueError, match="integrity gate failed"):
        run_weather_experiment(records, _reviews(records))


def test_runner_rejects_wrong_record_types():
    with pytest.raises(TypeError, match="EvidenceRecord"):
        run_weather_experiment([object()], [])
