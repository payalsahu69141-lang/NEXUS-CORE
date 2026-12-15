"""Manifest-driven CSV ingestion for structured scientific observations."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .scientific_data import ScientificObservation, SUPPORTED_DOMAINS


@dataclass(frozen=True)
class CsvDatasetManifest:
    """Explicit mapping from a licensed CSV source into the scientific schema."""

    dataset_id: str
    domain: str
    source: str
    license_id: str
    columns: Mapping[str, str]
    feature_columns: Mapping[str, str]
    units: Mapping[str, str]
    verified_value: str = "true"
    encoding: str = "utf-8"

    def __post_init__(self) -> None:
        for name in ("dataset_id", "source", "license_id"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-empty")
        if self.domain not in SUPPORTED_DOMAINS:
            raise ValueError(f"unsupported domain: {self.domain}")
        required = {"record_id", "entity_id", "episode_id", "timestamp"}
        missing = required - set(self.columns)
        if missing:
            raise ValueError(f"missing column mappings: {sorted(missing)}")
        if not self.feature_columns:
            raise ValueError("at least one feature column mapping is required")
        if set(self.units) - set(self.feature_columns):
            raise ValueError("units may only name declared features")
        if len(set(self.columns.values()) | set(self.feature_columns.values())) != (
            len(self.columns) + len(self.feature_columns)
        ):
            raise ValueError("each source CSV column must have one unambiguous mapping")


def load_csv_observations(
    csv_path: str | Path,
    manifest: CsvDatasetManifest,
) -> list[ScientificObservation]:
    """Read rows using only manifest-declared columns; no implicit inference."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    result: list[ScientificObservation] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding=manifest.encoding, newline="") as stream:
        reader = csv.DictReader(stream)
        headers = set(reader.fieldnames or ())
        expected = set(manifest.columns.values()) | set(manifest.feature_columns.values())
        missing = expected - headers
        if missing:
            raise ValueError(f"CSV missing mapped columns: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                record_id = row[manifest.columns["record_id"]].strip()
                if not record_id:
                    raise ValueError("record_id is empty")
                if record_id in seen_ids:
                    raise ValueError(f"duplicate record_id {record_id!r}")
                seen_ids.add(record_id)
                features = {
                    name: float(row[column])
                    for name, column in manifest.feature_columns.items()
                }
                verified = row.get(manifest.columns.get("verified", ""), manifest.verified_value)
                action_column = manifest.columns.get("action")
                action = row[action_column].strip() if action_column else "OBSERVE"
                result.append(ScientificObservation(
                    dataset_id=manifest.dataset_id,
                    record_id=record_id,
                    entity_id=row[manifest.columns["entity_id"]].strip(),
                    episode_id=row[manifest.columns["episode_id"]].strip(),
                    domain=manifest.domain,
                    timestamp=row[manifest.columns["timestamp"]].strip(),
                    features=features,
                    units=manifest.units,
                    source=manifest.source,
                    license_id=manifest.license_id,
                    verified=verified.strip().lower() in {"true", "1", "yes", "verified"},
                    action=action or "OBSERVE",
                ))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid CSV row {line_number}: {exc}") from exc
    if not result:
        raise ValueError("CSV contains no data rows")
    return result
