import json
from datetime import datetime, timedelta, timezone

import pytest

from nexus_core.weather_workflow import PersistentWeatherWorkflow


SOURCE_URI = (
    "https://archive-api.open-meteo.com/v1/archive"
    "?latitude=23.25&longitude=77.41&start_date=2025-01-01&end_date=2025-01-01"
)


def _open_meteo_payload(hours=10):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    times = [
        (start + timedelta(hours=index)).strftime("%Y-%m-%dT%H:00")
        for index in range(hours)
    ]
    return json.dumps({
        "latitude": 23.25,
        "longitude": 77.41,
        "utc_offset_seconds": 0,
        "timezone": "GMT",
        "hourly_units": {"temperature_2m": "°C"},
        "hourly": {
            "time": times,
            "temperature_2m": [20.0 + index * 0.4 for index in range(hours)],
        },
    })


def test_workflow_persists_imports_reviews_and_experiment_across_restart(tmp_path):
    evidence_path = tmp_path / "data" / "weather-evidence.jsonl"
    review_path = tmp_path / "data" / "weather-reviews.jsonl"
    workflow = PersistentWeatherWorkflow(evidence_path, review_path)

    imported = workflow.import_open_meteo(
        _open_meteo_payload(),
        source_uri=SOURCE_URI,
        collected_at="2025-01-02T00:00:00+00:00",
    )
    assert imported == 10
    assert len(workflow.records()) == 10
    assert len(workflow.pending_records()) == 10

    for record in workflow.records():
        workflow.review_evidence(
            record.evidence_id,
            decision="accepted",
            reviewer="human-reviewer",
            reviewed_at="2025-01-03T00:00:00+00:00",
            notes="Reviewed source and observation metadata.",
        )

    assert workflow.pending_records() == ()
    report = workflow.run_experiment()
    assert report.imported_evidence_count == 10
    assert report.accepted_evidence_count == 10
    assert report.dataset_example_count == 10
    assert report.baseline.evaluated_examples >= 1

    restarted = PersistentWeatherWorkflow(evidence_path, review_path)
    assert restarted.records() == workflow.records()
    assert restarted.reviews() == workflow.reviews()
    assert restarted.run_experiment().experiment_fingerprint == report.experiment_fingerprint


def test_imported_evidence_is_never_automatically_accepted(tmp_path):
    workflow = PersistentWeatherWorkflow(
        tmp_path / "evidence.jsonl",
        tmp_path / "reviews.jsonl",
    )
    workflow.import_open_meteo(
        _open_meteo_payload(4),
        source_uri=SOURCE_URI,
        collected_at="2025-01-02T00:00:00+00:00",
    )
    assert len(workflow.pending_records()) == 4
    assert workflow.reviews() == ()


def test_workflow_freshness_assessment_is_report_only(tmp_path):
    workflow = PersistentWeatherWorkflow(
        tmp_path / "evidence.jsonl",
        tmp_path / "reviews.jsonl",
    )
    workflow.import_open_meteo(
        _open_meteo_payload(4),
        source_uri=SOURCE_URI,
        collected_at="2025-01-02T00:00:00+00:00",
    )

    result = workflow.assess_freshness(
        source_updated_at="2025-01-01T23:30:00Z",
        fetched_at="2025-01-02T00:00:00Z",
        max_age_seconds=3600,
    )

    assert result.is_fresh is True
    assert len(workflow.records()) == 4
    assert len(workflow.pending_records()) == 4
    assert workflow.reviews() == ()


def test_workflow_rejects_review_for_unknown_evidence(tmp_path):
    workflow = PersistentWeatherWorkflow(
        tmp_path / "evidence.jsonl",
        tmp_path / "reviews.jsonl",
    )
    with pytest.raises(ValueError, match="unknown evidence"):
        workflow.review_evidence(
            "missing-id",
            decision="accepted",
            reviewer="human-reviewer",
            reviewed_at="2025-01-03T00:00:00+00:00",
        )


def test_workflow_preserves_latest_review_decision(tmp_path):
    workflow = PersistentWeatherWorkflow(
        tmp_path / "evidence.jsonl",
        tmp_path / "reviews.jsonl",
    )
    workflow.import_open_meteo(
        _open_meteo_payload(4),
        source_uri=SOURCE_URI,
        collected_at="2025-01-02T00:00:00+00:00",
    )
    record = workflow.records()[0]
    workflow.review_evidence(
        record.evidence_id,
        decision="accepted",
        reviewer="reviewer-one",
        reviewed_at="2025-01-03T00:00:00+00:00",
    )
    workflow.review_evidence(
        record.evidence_id,
        decision="rejected",
        reviewer="reviewer-two",
        reviewed_at="2025-01-04T00:00:00+00:00",
        notes="Second review supersedes the earlier decision.",
    )
    assert record not in workflow.pending_records()
    assert [item.decision for item in workflow.reviews()] == ["accepted", "rejected"]
