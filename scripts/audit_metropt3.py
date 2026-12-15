"""Streaming integrity audit for a locally downloaded UCI MetroPT-3 CSV."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

EXPECTED_ROWS = 1_516_948
CSV_NAME = "MetroPT3(AirCompressor).csv"
FEATURES = (
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature",
    "Motor_current", "COMP", "DV_eletric", "Towers", "MPG", "LPS",
    "Pressure_switch", "Oil_level", "Caudal_impulses",
)
REQUIRED_COLUMNS = {"timestamp", *FEATURES}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_csv(
    path: Path, timezone_name: str, *, expected_rows: int = EXPECTED_ROWS
) -> dict:
    zone = ZoneInfo(timezone_name)
    deltas: Counter[float] = Counter()
    missing_cells = 0
    invalid_numeric = 0
    duplicate_ids = 0
    non_increasing_ids = 0
    duplicate_timestamps = 0
    out_of_order_timestamps = 0
    rows = 0
    previous_id = None
    previous_time = None
    min_time = None
    max_time = None
    min_delta = None
    max_delta = None

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = set(reader.fieldnames or ())
        missing_columns = sorted(REQUIRED_COLUMNS - headers)
        if missing_columns:
            raise ValueError(f"missing required columns: {missing_columns}")
        has_index = "index" in headers

        for row in reader:
            rows += 1
            required_values = [row.get(name) for name in REQUIRED_COLUMNS]
            if has_index:
                required_values.append(row.get("index"))
            if any(value is None or not value.strip() for value in required_values):
                missing_cells += 1
                # Do not infer continuity across a row that failed validation.
                previous_id = None
                previous_time = None
                continue

            try:
                row_id = int(row["index"]) if has_index else None
                timestamp = datetime.fromisoformat(row["timestamp"].strip())
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=zone)
                else:
                    timestamp = timestamp.astimezone(zone)
                values = [float(row[name]) for name in FEATURES]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("non-finite sensor value")
            except (TypeError, ValueError):
                invalid_numeric += 1
                # Do not infer continuity across a row that failed validation.
                previous_id = None
                previous_time = None
                continue

            if has_index:
                if previous_id is not None:
                    if row_id == previous_id:
                        duplicate_ids += 1
                    if row_id <= previous_id:
                        non_increasing_ids += 1
                previous_id = row_id

            if previous_time is not None:
                delta = (timestamp - previous_time).total_seconds()
                if delta == 0:
                    duplicate_timestamps += 1
                elif delta < 0:
                    out_of_order_timestamps += 1
                else:
                    deltas[delta] += 1
                    min_delta = delta if min_delta is None else min(min_delta, delta)
                    max_delta = delta if max_delta is None else max(max_delta, delta)
            previous_time = timestamp
            min_time = timestamp if min_time is None else min(min_time, timestamp)
            max_time = timestamp if max_time is None else max(max_time, timestamp)

    id_checks_passed = (
        duplicate_ids == 0 and non_increasing_ids == 0 if has_index else True
    )
    return {
        "csv_path": str(path),
        "csv_size_bytes": path.stat().st_size,
        "csv_sha256": sha256_file(path),
        "rows_observed": rows,
        "expected_rows": expected_rows,
        "row_count_matches_metadata": rows == expected_rows,
        "missing_columns": missing_columns,
        "index_column_present": has_index,
        "duplicate_ids": duplicate_ids if has_index else None,
        "non_increasing_ids": non_increasing_ids if has_index else None,
        "rows_with_missing_cells": missing_cells,
        "rows_with_invalid_values": invalid_numeric,
        "duplicate_timestamps": duplicate_timestamps,
        "out_of_order_timestamps": out_of_order_timestamps,
        "first_timestamp": min_time.isoformat() if min_time else None,
        "last_timestamp": max_time.isoformat() if max_time else None,
        "positive_interval_seconds": dict(sorted(deltas.items())),
        "min_positive_interval_seconds": min_delta,
        "max_positive_interval_seconds": max_delta,
        "timezone_interpretation": timezone_name,
        "audit_passed": (
            rows == expected_rows and missing_cells == 0 and invalid_numeric == 0
            and id_checks_passed and duplicate_timestamps == 0
            and out_of_order_timestamps == 0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="path to extracted UCI CSV")
    parser.add_argument("--timezone", required=True, help="IANA timezone for naive timestamps")
    parser.add_argument("--archive", type=Path, help="optional original ZIP; its SHA-256 is reported")
    args = parser.parse_args()

    if args.archive:
        if not zipfile.is_zipfile(args.archive):
            raise SystemExit("archive is not a valid ZIP file")
        with zipfile.ZipFile(args.archive) as archive:
            matches = [name for name in archive.namelist() if Path(name).name == CSV_NAME]
            if len(matches) != 1:
                raise SystemExit(f"expected exactly one {CSV_NAME!r} in ZIP; found {len(matches)}")
        print(json.dumps({
            "archive_path": str(args.archive),
            "archive_size_bytes": args.archive.stat().st_size,
            "archive_sha256": sha256_file(args.archive),
            "csv_member": matches[0],
        }, indent=2))

    report = audit_csv(args.csv, args.timezone)
    print(json.dumps(report, indent=2))
    return 0 if report["audit_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
