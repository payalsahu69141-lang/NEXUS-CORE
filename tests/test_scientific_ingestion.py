import pytest

from nexus_core.scientific_ingestion import CsvDatasetManifest, load_csv_observations


def manifest():
    return CsvDatasetManifest(
        dataset_id="demo",
        domain="engineering",
        source="https://example.org/data",
        license_id="CC-BY-4.0",
        columns={
            "record_id": "id", "entity_id": "sensor", "episode_id": "run",
            "timestamp": "time", "verified": "verified", "action": "event",
        },
        feature_columns={"pressure": "p", "temperature": "t"},
        units={"pressure": "kPa", "temperature": "degC"},
    )


def test_loads_only_manifest_mapped_fields(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text(
        "id,sensor,run,time,verified,event,p,t,ignored\n"
        "r1,s1,e1,2026-01-01T00:00:00+00:00,true,VALVE,10,22,secret-column\n",
        encoding="utf-8",
    )
    rows = load_csv_observations(path, manifest())
    assert len(rows) == 1
    assert rows[0].features == {"pressure": 10.0, "temperature": 22.0}
    assert rows[0].verified is True
    assert rows[0].action == "VALVE"


def test_rejects_duplicate_record_ids(tmp_path):
    path = tmp_path / "duplicates.csv"
    line = "r1,s1,e1,2026-01-01T00:00:00+00:00,true,VALVE,10,22"
    path.write_text(
        "id,sensor,run,time,verified,event,p,t\n" + line + "\n" + line + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate record_id"):
        load_csv_observations(path, manifest())


def test_requires_explicit_license_and_source():
    with pytest.raises(ValueError, match="license_id"):
        CsvDatasetManifest(
            dataset_id="d", domain="engineering", source="x", license_id="",
            columns={"record_id":"id","entity_id":"e","episode_id":"ep","timestamp":"ts"},
            feature_columns={"x":"x"}, units={"x":"m"},
        )
