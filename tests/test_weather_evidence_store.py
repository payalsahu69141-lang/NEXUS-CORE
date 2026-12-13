import json

import pytest

from nexus_core.evidence_ingestion import parse_jsonl
from nexus_core.weather_evidence_store import JsonlWeatherEvidenceStore


def _record(evidence_id="e-1"):
    row = {
        "evidence_id": evidence_id,
        "subject": "weather:grid:23,77",
        "relation": "temperature_2m",
        "value": "28.5",
        "unit": "°C",
        "source_name": "Open-Meteo Historical Weather API",
        "source_uri": "https://archive-api.open-meteo.com/v1/archive?latitude=23&longitude=77",
        "collected_at": "2026-12-13T12:00:00+05:30",
        "observed_at": "2026-12-13T11:00:00+05:30",
    }
    return parse_jsonl(json.dumps(row))[0]


def test_store_persists_records_and_preserves_order(tmp_path):
    path = tmp_path / "evidence" / "weather.jsonl"
    store = JsonlWeatherEvidenceStore(path)
    assert store.read_all() == ()
    assert store.append(_record("e-1")) == 1
    assert store.append_many((_record("e-2"), _record("e-3"))) == 3
    loaded = store.read_all()
    assert [item.evidence_id for item in loaded] == ["e-1", "e-2", "e-3"]
    assert loaded[0] == _record("e-1")


def test_store_rejects_duplicate_ids_before_appending(tmp_path):
    store = JsonlWeatherEvidenceStore(tmp_path / "weather.jsonl")
    store.append(_record("e-1"))
    with pytest.raises(ValueError, match="already exists"):
        store.append_many((_record("e-2"), _record("e-1")))
    assert [item.evidence_id for item in store.read_all()] == ["e-1"]


def test_store_rejects_empty_batches_and_wrong_types(tmp_path):
    store = JsonlWeatherEvidenceStore(tmp_path / "weather.jsonl")
    with pytest.raises(ValueError, match="must not be empty"):
        store.append_many(())
    with pytest.raises(TypeError, match="EvidenceRecord"):
        store.append(object())


def test_store_rejects_corrupt_records_and_duplicate_lines(tmp_path):
    path = tmp_path / "weather.jsonl"
    path.write_text('{"evidence_id":"bad"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid fields"):
        JsonlWeatherEvidenceStore(path).read_all()

    record = _record("e-1")
    from nexus_core.weather_evidence_store import _serialize
    path.write_text(_serialize(record) + _serialize(record), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate evidence ID"):
        JsonlWeatherEvidenceStore(path).read_all()


def test_store_rejects_invalid_record_fields(tmp_path):
    path = tmp_path / "weather.jsonl"
    record = _record()
    payload = {
        "evidence_id": record.evidence_id,
        "subject": record.subject,
        "relation": record.relation,
        "value": record.value,
        "unit": record.unit,
        "source_name": record.source_name,
        "source_uri": record.source_uri,
        "collected_at": "not-a-timestamp",
        "observed_at": record.observed_at,
        "content_sha256": record.content_sha256,
    }
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid evidence record"):
        JsonlWeatherEvidenceStore(path).read_all()
