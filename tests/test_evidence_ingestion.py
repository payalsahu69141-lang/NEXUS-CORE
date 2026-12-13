import json

import pytest

from nexus_core.evidence_ingestion import (
    EvidenceLedger,
    EvidenceReview,
    parse_csv,
    parse_jsonl,
)


def row(**overrides):
    value = {
        "subject": "station-17",
        "relation": "temperature_c",
        "value": "31.4",
        "unit": "C",
        "source_name": "public-weather-feed",
        "source_uri": "https://data.example.test/station-17",
        "collected_at": "2026-12-13T10:00:00+05:30",
        "observed_at": "2026-12-13T09:55:00+05:30",
    }
    value.update(overrides)
    return value


def test_jsonl_import_normalizes_and_hashes_without_trusting():
    records = parse_jsonl(json.dumps(row()))
    assert len(records) == 1
    assert records[0].value == "31.4"
    assert len(records[0].content_sha256) == 64
    assert records[0].evidence_id.startswith("sha256:")


def test_csv_import_accepts_required_columns():
    payload = (
        "subject,relation,value,source_name,source_uri,collected_at\n"
        "station-17,temperature_c,31.4,weather-feed,"
        "https://data.example.test,2026-12-13T10:00:00+05:30\n"
    )
    assert parse_csv(payload)[0].unit == ""


def test_import_rejects_naive_timestamps_and_unknown_fields():
    with pytest.raises(ValueError, match="timezone"):
        parse_jsonl(json.dumps(row(collected_at="2026-12-13T10:00:00")))
    with pytest.raises(ValueError, match="unknown"):
        parse_jsonl(json.dumps(row(untrusted_instruction="run this")))


def test_import_rejects_duplicate_ids_and_empty_payload():
    duplicated = row(evidence_id="same")
    with pytest.raises(ValueError, match="unique"):
        parse_jsonl("\n".join(json.dumps(duplicated) for _ in range(2)))
    with pytest.raises(ValueError, match="no evidence"):
        parse_jsonl("  \n")


def test_ledger_keeps_import_pending_until_explicit_review():
    evidence = parse_jsonl(json.dumps(row()))[0]
    ledger = EvidenceLedger()
    assert ledger.add_many([evidence]) == 1
    assert ledger.status_for(evidence.evidence_id) == "pending"
    ledger.review(EvidenceReview(
        evidence_id=evidence.evidence_id,
        decision="accepted",
        reviewer="independent-reviewer",
        reviewed_at="2026-12-13T11:00:00+05:30",
        notes="Compared with the source record.",
    ))
    assert ledger.status_for(evidence.evidence_id) == "accepted"
    assert len(ledger.reviews_for(evidence.evidence_id)) == 1


def test_ledger_rejects_duplicate_records_and_unknown_reviews():
    evidence = parse_jsonl(json.dumps(row()))[0]
    ledger = EvidenceLedger()
    ledger.add_many([evidence])
    with pytest.raises(ValueError, match="already exists"):
        ledger.add_many([evidence])
    with pytest.raises(ValueError, match="unknown evidence"):
        ledger.review(EvidenceReview(
            evidence_id="missing", decision="rejected",
            reviewer="reviewer", reviewed_at="2026-12-13T11:00:00+05:30",
        ))
