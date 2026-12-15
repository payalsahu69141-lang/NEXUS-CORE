from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json

import pytest

from nexus_core.evidence_ingestion import EvidenceReview, parse_jsonl
from nexus_core.weather_dataset_gate import build_verified_weather_dataset


def _record(index):
    observed = datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(hours=index)
    row = {
        "subject": "weather:grid:23.25,77.45",
        "relation": "temperature_2m",
        "value": str(20 + index),
        "unit": "°C",
        "source_name": "test-weather-source",
        "source_uri": "https://weather.example.test/archive",
        "collected_at": "2026-12-15T10:00:00+00:00",
        "observed_at": observed.isoformat(),
    }
    return parse_jsonl(json.dumps(row))[0]


def _review(record, decision="accepted", reviewed_at="2026-12-16T10:00:00+00:00"):
    return EvidenceReview(
        evidence_id=record.evidence_id,
        decision=decision,
        reviewer="human-reviewer",
        reviewed_at=reviewed_at,
    )


def test_verified_gate_checks_hash_and_builds_reviewed_dataset():
    records = [_record(index) for index in range(10)]
    reviews = [_review(record) for record in records]
    result = build_verified_weather_dataset(records, reviews)
    assert result.provenance.verified_hash_count == 10
    assert result.provenance.hash_mismatch_count == 0
    assert result.dataset.total_examples == 10
    assert len(result.dataset.training) > 0
    assert len(result.dataset.validation) > 0
    assert len(result.dataset.test) > 0


def test_integrity_mismatch_blocks_dataset_without_mutating_evidence():
    original = _record(0)
    altered = replace(original, value="999")
    with pytest.raises(ValueError, match="integrity gate failed"):
        build_verified_weather_dataset([altered], [_review(altered)])
    assert altered.value == "999"


def test_latest_human_review_uses_reviewed_at_not_input_order():
    records = [_record(index) for index in range(4)]
    reviews = []
    for record in records:
        reviews.extend([
            _review(record, "rejected", "2026-12-16T09:00:00+00:00"),
            _review(record, "accepted", "2026-12-16T11:00:00+00:00"),
        ])
    result = build_verified_weather_dataset(records, list(reversed(reviews)))
    assert result.dataset.total_examples == 4


def test_pending_and_rejected_records_remain_excluded():
    records = [_record(index) for index in range(6)]
    reviews = [
        _review(records[0], "accepted"),
        _review(records[1], "rejected"),
        _review(records[3], "accepted"),
        _review(records[4], "accepted"),
    ]
    result = build_verified_weather_dataset(records, reviews)
    assert result.dataset.excluded_pending == 2
    assert result.dataset.excluded_rejected == 1
    assert result.dataset.total_examples == 3


def test_conflicting_same_time_review_decisions_are_rejected():
    record = _record(0)
    reviews = [
        _review(record, "accepted"),
        _review(record, "rejected"),
    ]
    with pytest.raises(ValueError, match="conflicting review decisions"):
        build_verified_weather_dataset([record], reviews)
