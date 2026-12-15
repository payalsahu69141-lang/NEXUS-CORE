import pytest
from nexus_core.metropt3 import MetroPT3Manifest, iter_metropt3_observations, FEATURE_UNITS


def test_streams_metropt3_rows_and_requires_explicit_verification(tmp_path):
    path = tmp_path / "metro.csv"
    headers = ["index", "timestamp", *FEATURE_UNITS]
    values = ["0", "2020-02-01 00:00:00", *["1.0"] * len(FEATURE_UNITS)]
    path.write_text(",".join(headers) + "\n" + ",".join(values) + "\n", encoding="utf-8")
    rows = list(iter_metropt3_observations(path, manifest=MetroPT3Manifest(timezone_name="Europe/Lisbon")))
    assert len(rows) == 1
    assert rows[0].verified is False
    assert rows[0].domain == "engineering"
    assert rows[0].features["TP2"] == 1.0


def test_rejects_out_of_order_timestamps(tmp_path):
    path = tmp_path / "metro.csv"
    headers = ["index", "timestamp", *FEATURE_UNITS]
    row1 = ["0", "2020-02-01 00:00:10", *["1.0"] * len(FEATURE_UNITS)]
    row2 = ["1", "2020-02-01 00:00:00", *["1.0"] * len(FEATURE_UNITS)]
    path.write_text(",".join(headers) + "\n" + ",".join(row1) + "\n" + ",".join(row2) + "\n", encoding="utf-8")
    iterator = iter_metropt3_observations(path, manifest=MetroPT3Manifest(timezone_name="Europe/Lisbon"))
    next(iterator)
    with pytest.raises(ValueError, match="not chronological"):
        next(iterator)


def test_requires_explicit_timezone_manifest(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="explicit MetroPT3Manifest"):
        next(iter_metropt3_observations(path))


def test_streams_metropt3_rows_when_optional_index_column_is_absent(tmp_path):
    path = tmp_path / "metro-no-index.csv"
    headers = ["timestamp", *FEATURE_UNITS]
    values = ["2020-02-01 00:00:00", *["1.0"] * len(FEATURE_UNITS)]
    path.write_text(",".join(headers) + "\\n" + ",".join(values) + "\\n", encoding="utf-8")
    rows = list(iter_metropt3_observations(
        path, manifest=MetroPT3Manifest(timezone_name="Europe/Lisbon")
    ))
    assert len(rows) == 1
    assert rows[0].record_id == "row-1"
    assert rows[0].verified is False
    assert rows[0].features["TP2"] == 1.0
