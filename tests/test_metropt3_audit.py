import csv

import pytest

from scripts.audit_metropt3 import FEATURES, audit_csv


HEADERS = ["index", "timestamp", *FEATURES]


def write_rows(path, rows, headers=HEADERS):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_row(index, timestamp, **overrides):
    row = {"index": str(index), "timestamp": timestamp}
    row.update({name: "1.0" for name in FEATURES})
    row.update(overrides)
    return row


def test_audit_passes_clean_small_fixture_and_reports_intervals(tmp_path):
    path = tmp_path / "clean.csv"
    write_rows(path, [
        make_row(0, "2020-02-01 00:00:00"),
        make_row(1, "2020-02-01 00:00:10"),
    ])

    report = audit_csv(path, "Europe/Lisbon", expected_rows=2)

    assert report["audit_passed"] is True
    assert report["rows_observed"] == 2
    assert report["positive_interval_seconds"] == {10.0: 1}
    assert len(report["csv_sha256"]) == 64


def test_audit_rejects_duplicate_timestamp(tmp_path):
    path = tmp_path / "duplicate.csv"
    write_rows(path, [
        make_row(0, "2020-02-01 00:00:00"),
        make_row(1, "2020-02-01 00:00:00"),
    ])

    report = audit_csv(path, "Europe/Lisbon", expected_rows=2)

    assert report["duplicate_timestamps"] == 1
    assert report["audit_passed"] is False


def test_audit_rejects_missing_sensor_value(tmp_path):
    path = tmp_path / "missing.csv"
    write_rows(path, [
        make_row(0, "2020-02-01 00:00:00", TP2=""),
    ])

    report = audit_csv(path, "Europe/Lisbon", expected_rows=1)

    assert report["rows_with_missing_cells"] == 1
    assert report["audit_passed"] is False


def test_audit_rejects_missing_required_column(tmp_path):
    path = tmp_path / "bad_headers.csv"
    write_rows(path, [make_row(0, "2020-02-01 00:00:00")],
               headers=[name for name in HEADERS if name != "TP2"])

    with pytest.raises(ValueError, match="TP2"):
        audit_csv(path, "Europe/Lisbon", expected_rows=1)


def test_audit_does_not_bridge_invalid_rows_for_interval_stats(tmp_path):
    path = tmp_path / "gap.csv"
    write_rows(path, [
        make_row(0, "2020-02-01 00:00:00"),
        make_row(1, "2020-02-01 00:00:10", TP2="not-a-number"),
        make_row(2, "2020-02-01 00:00:20"),
    ])

    report = audit_csv(path, "Europe/Lisbon", expected_rows=3)

    assert report["rows_with_invalid_values"] == 1
    assert report["positive_interval_seconds"] == {}
    assert report["audit_passed"] is False
