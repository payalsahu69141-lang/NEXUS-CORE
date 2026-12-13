from pathlib import Path

import pytest

from nexus_core.evidence_ingestion import EvidenceReview
from nexus_core.weather_review_store import JsonlWeatherReviewStore


def _event(decision="accepted", evidence_id="e-1"):
    return EvidenceReview(
        evidence_id=evidence_id,
        decision=decision,
        reviewer="human-reviewer",
        reviewed_at="2025-01-01T00:00:00+00:00",
        notes="checked against source metadata",
    )


def test_store_appends_and_reads_ordered_review_history(tmp_path):
    path = tmp_path / "reviews" / "weather.jsonl"
    store = JsonlWeatherReviewStore(path, known_evidence_ids={"e-1"})
    assert store.read_all() == ()
    assert store.append(_event("accepted")) == 1
    assert store.append(_event("rejected")) == 2
    events = store.read_all()
    assert [item.decision for item in events] == ["accepted", "rejected"]


def test_store_rejects_unknown_evidence_and_wrong_event_types(tmp_path):
    store = JsonlWeatherReviewStore(tmp_path / "reviews.jsonl", known_evidence_ids={"e-1"})
    with pytest.raises(ValueError, match="unknown evidence"):
        store.append(_event(evidence_id="e-2"))
    with pytest.raises(TypeError, match="EvidenceReview"):
        store.append(object())


def test_store_rejects_corrupt_or_extra_fields(tmp_path):
    path = tmp_path / "reviews.jsonl"
    path.write_text('{"evidence_id":"e-1","decision":"accepted"}\n', encoding="utf-8")
    store = JsonlWeatherReviewStore(path, known_evidence_ids={"e-1"})
    with pytest.raises(ValueError, match="invalid fields"):
        store.read_all()


def test_store_requires_valid_known_ids(tmp_path):
    with pytest.raises(ValueError, match="non-empty"):
        JsonlWeatherReviewStore(tmp_path / "reviews.jsonl", known_evidence_ids={" "})
