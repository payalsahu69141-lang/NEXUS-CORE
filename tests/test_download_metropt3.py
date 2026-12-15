import hashlib
from pathlib import Path
import zipfile

import pytest

from scripts.download_metropt3 import CSV_NAME, extract_csv


def test_extracts_expected_csv_and_reports_digest(tmp_path):
    archive = tmp_path / "source.zip"
    expected = b"index,timestamp,TP2\n0,2020-02-01 00:00:00,1.0\n"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("nested/" + CSV_NAME, expected)

    output = tmp_path / "raw" / CSV_NAME
    report = extract_csv(archive, output)

    assert output.read_bytes() == expected
    assert report["csv_sha256"] == hashlib.sha256(expected).hexdigest()
    assert report["archive_member"] == "nested/" + CSV_NAME


def test_rejects_zip_without_expected_csv(tmp_path):
    archive = tmp_path / "wrong.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("other.csv", "a,b\n")

    with pytest.raises(ValueError, match="expected exactly one"):
        extract_csv(archive, tmp_path / CSV_NAME)


def test_rejects_invalid_archive(tmp_path):
    archive = tmp_path / "invalid.zip"
    archive.write_text("not a zip")

    with pytest.raises(ValueError, match="valid ZIP"):
        extract_csv(archive, tmp_path / CSV_NAME)
