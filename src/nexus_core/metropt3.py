"""Source-specific, streaming adapter for the UCI MetroPT-3 CSV."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .scientific_data import ScientificObservation

DATASET_ID = "uci-metropt-3"
SOURCE = "https://archive.ics.uci.edu/dataset/791/metropt+3+dataset"
LICENSE_ID = "CC-BY-4.0"
FEATURE_UNITS = {
    "TP2": "bar", "TP3": "bar", "H1": "bar", "DV_pressure": "bar",
    "Reservoirs": "bar", "Oil_temperature": "degC", "Motor_current": "A",
    "COMP": "state", "DV_eletric": "state", "Towers": "state", "MPG": "state",
    "LPS": "state", "Pressure_switch": "state", "Oil_level": "state",
    "Caudal_impulses": "count",
}


@dataclass(frozen=True)
class MetroPT3Manifest:
    timezone_name: str
    row_id_column: str = "index"
    timestamp_column: str = "timestamp"
    verified: bool = False

    def __post_init__(self) -> None:
        try:
            ZoneInfo(self.timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"unknown timezone: {self.timezone_name}") from exc


def iter_metropt3_observations(
    csv_path: str | Path, *, manifest: MetroPT3Manifest | None = None,
) -> Iterator[ScientificObservation]:
    """Stream rows; never loads the 200+ MB source file into memory.

    Set verified=True only after independently checking the downloaded
    archive digest, source attribution/license, and CSV integrity.
    """
    if manifest is None:
        raise ValueError("an explicit MetroPT3Manifest with timezone_name is required")
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    zone = ZoneInfo(manifest.timezone_name)
    required = {manifest.timestamp_column, *FEATURE_UNITS}
    previous_row_id: int | None = None
    previous_time: datetime | None = None
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = set(reader.fieldnames or ())
        missing = required - headers
        if missing:
            raise ValueError(f"MetroPT-3 CSV missing columns: {sorted(missing)}")
        has_row_id = manifest.row_id_column in headers
        for line_number, row in enumerate(reader, start=2):
            try:
                if has_row_id:
                    record_id = row[manifest.row_id_column].strip()
                    if not record_id:
                        raise ValueError("row id is empty")
                    numeric_row_id = int(record_id)
                    if previous_row_id is not None and numeric_row_id <= previous_row_id:
                        raise ValueError("row ids must be strictly increasing")
                    previous_row_id = numeric_row_id
                else:
                    # The published CSV may omit its optional index column.
                    # Use the physical data-row number as a stable local ID.
                    record_id = f"row-{line_number - 1}"
                parsed = datetime.fromisoformat(row[manifest.timestamp_column].strip())
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=zone)
                else:
                    parsed = parsed.astimezone(zone)
                if previous_time is not None and parsed < previous_time:
                    raise ValueError("timestamps are not chronological")
                if previous_time == parsed:
                    raise ValueError("duplicate timestamp")
                previous_time = parsed
                features = {name: float(row[name]) for name in FEATURE_UNITS}
                yield ScientificObservation(
                    dataset_id=DATASET_ID, record_id=record_id,
                    entity_id="metropt3-apu", episode_id="continuous-run",
                    domain="engineering", timestamp=parsed.isoformat(),
                    features=features, units=FEATURE_UNITS,
                    source=SOURCE, license_id=LICENSE_ID,
                    verified=manifest.verified, action="OBSERVE",
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid MetroPT-3 row {line_number}: {exc}") from exc
