"""Download and safely extract the official UCI MetroPT-3 archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
import zipfile

URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
CSV_NAME = "MetroPT3(AirCompressor).csv"
MAX_ARCHIVE_BYTES = 500 * 1024 * 1024
MAX_CSV_BYTES = 1024 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_csv(archive_path: Path, csv_path: Path) -> dict[str, str | int]:
    """Extract exactly the expected CSV member atomically; reject unsafe archives."""
    if not zipfile.is_zipfile(archive_path):
        raise ValueError("download is not a valid ZIP archive")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        matches = [item for item in archive.infolist() if Path(item.filename).name == CSV_NAME]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one {CSV_NAME!r}; found {len(matches)}")
        member = matches[0]
        if member.file_size <= 0 or member.file_size > MAX_CSV_BYTES:
            raise ValueError("CSV member size is outside the permitted range")
        fd, temporary_name = tempfile.mkstemp(prefix=csv_path.name + ".", dir=csv_path.parent)
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            with archive.open(member) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            if temporary.stat().st_size != member.file_size:
                raise ValueError("extracted size does not match ZIP metadata")
            os.replace(temporary, csv_path)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "csv_path": str(csv_path),
        "csv_size_bytes": csv_path.stat().st_size,
        "csv_sha256": sha256_file(csv_path),
        "archive_member": member.filename,
    }


def download(url: str, archive_path: Path, expected_sha256: str | None = None) -> str:
    """Stream an archive to disk; optional digest pin must come from a trusted record."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=archive_path.name + ".", dir=archive_path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    digest = hashlib.sha256()
    size = 0
    try:
        with urlopen(url, timeout=60) as response, temporary.open("wb") as target:
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_ARCHIVE_BYTES:
                    raise ValueError("archive exceeds the 500 MiB safety limit")
                digest.update(chunk)
                target.write(chunk)
        actual = digest.hexdigest()
        if expected_sha256 and actual.lower() != expected_sha256.lower():
            raise ValueError("archive SHA-256 does not match the supplied trusted digest")
        if not zipfile.is_zipfile(temporary):
            raise ValueError("downloaded content is not a valid ZIP archive")
        os.replace(temporary, archive_path)
        return actual
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/metropt3"))
    parser.add_argument("--expected-sha256", help="optional digest from an independently trusted source")
    args = parser.parse_args()
    archive_path = args.output_dir / "metropt3.zip"
    csv_path = args.output_dir / CSV_NAME
    archive_hash = download(URL, archive_path, args.expected_sha256)
    report = extract_csv(archive_path, csv_path)
    report.update({
        "archive_path": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_hash,
        "verified": False,
        "note": "Download and hashes are recorded; independent provenance review is still required.",
    })
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
