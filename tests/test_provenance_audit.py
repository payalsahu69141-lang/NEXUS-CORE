from dataclasses import replace
import json

import pytest

from nexus_core.evidence_ingestion import parse_jsonl
from nexus_core.provenance_audit import audit_evidence_provenance


def _record(**overrides):
    row = {
        "subject": "weather:grid-cell:23.25,77.41",
        "relation": "temperature_2m",
        "value": "28.5",
        "unit": "°C",
        "source_name": "weather-feed",
        "source_uri": "https://weather.example.test/data",
        "collected_at": "2026-12-15T10:00:00+00:00",
        "observed_at": "2026-12-15T09:00:00+00:00",
    }
    row.update(overrides)
    return parse_jsonl(json.dumps(row))[0]


def test_audit_verifies_hash_and_reports_source_uri_metadata():
    report = audit_evidence_provenance([_record()])
    assert report.total_records == 1
    assert report.verified_hash_count == 1
    assert report.hash_mismatch_count == 0
    item = report.records[0]
    assert item.uri_scheme == "https"
    assert item.uri_host == "weather.example.test"
    assert item.uri_parse_error is False
    assert item.content_hash_matches is True
    assert item.observed_after_collection is False


def test_audit_verifies_hashes_with_non_utc_offsets():
    record = _record(
        collected_at="2026-12-15T10:00:00+05:30",
        observed_at="2026-12-15T09:00:00+05:30",
    )
    report = audit_evidence_provenance([record])
    assert report.verified_hash_count == 1
    assert report.hash_mismatch_count == 0


def test_audit_flags_hash_mismatch_without_mutating_record():
    record = _record()
    altered = replace(record, value="99.0")
    report = audit_evidence_provenance([altered])
    assert report.hash_mismatch_count == 1
    assert report.verified_hash_count == 0
    assert altered.value == "99.0"


def test_audit_reports_missing_observation_time_and_future_observation():
    missing = _record(observed_at=None)
    future = _record(observed_at="2026-12-15T11:00:00+00:00")
    report = audit_evidence_provenance([missing, future])
    assert report.missing_observation_time_count == 1
    assert report.observation_after_collection_count == 1
    assert report.records[0].observed_after_collection is False
    assert report.records[1].observed_after_collection is True


def test_audit_counts_duplicate_content_hashes():
    record = _record()
    report = audit_evidence_provenance([record, record])
    assert report.duplicate_content_hash_count == 1


def test_audit_handles_uri_without_host_as_metadata_not_truth():
    record = _record(source_uri="urn:example:weather")
    item = audit_evidence_provenance([record]).records[0]
    assert item.uri_scheme == "urn"
    assert item.uri_host == ""
    assert item.uri_parse_error is False


def test_audit_rejects_non_evidence_items():
    with pytest.raises(TypeError, match="EvidenceRecord"):
        audit_evidence_provenance([{"source": "untrusted"}])
