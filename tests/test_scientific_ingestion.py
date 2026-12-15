import pytest
from nexus_core.scientific_ingestion import CsvDatasetManifest, load_csv_observations


def test_manifest_csv_loader(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("id,sensor,episode,time,verified,value\nr1,s1,e1,2026-01-01T00:00:00+00:00,true,2.5\n", encoding="utf-8")
    manifest = CsvDatasetManifest(
        dataset_id="d", domain="engineering", source="https://example.org", license_id="CC-BY-4.0",
        columns={"record_id":"id","entity_id":"sensor","episode_id":"episode","timestamp":"time","verified":"verified"},
        feature_columns={"pressure":"value"}, units={"pressure":"kPa"},
    )
    rows = load_csv_observations(path, manifest)
    assert len(rows) == 1 and rows[0].features["pressure"] == 2.5 and rows[0].verified


def test_duplicate_ids_rejected(tmp_path):
    path = tmp_path / "duplicate.csv"
    path.write_text("id,sensor,episode,time,value\nr1,s1,e1,2026-01-01T00:00:00+00:00,2\nr1,s1,e1,2026-01-01T00:01:00+00:00,3\n", encoding="utf-8")
    manifest = CsvDatasetManifest(
        dataset_id="d", domain="engineering", source="s", license_id="CC-BY-4.0",
        columns={"record_id":"id","entity_id":"sensor","episode_id":"episode","timestamp":"time"},
        feature_columns={"x":"value"}, units={"x":"unit"},
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_csv_observations(path, manifest)
