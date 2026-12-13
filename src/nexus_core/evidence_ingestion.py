"""Provenance-first ingestion of externally collected real-world evidence.

This module normalizes caller-supplied JSONL/CSV. It does not fetch URLs,
certify truth, execute imported content, or train model parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import csv
import hashlib
import io
import json
from typing import Iterable, Literal, Mapping

MAX_IMPORT_BYTES = 5 * 1024 * 1024
MAX_IMPORT_RECORDS = 10_000
_REQUIRED = {"subject", "relation", "value", "source_name", "source_uri", "collected_at"}
_OPTIONAL = {"evidence_id", "unit", "observed_at"}
_ALLOWED = _REQUIRED | _OPTIONAL


def _timestamp(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed.isoformat()


def _text(row: Mapping[str, object], field: str, *, required: bool = True) -> str:
    value = row.get(field)
    if value is None and not required:
        return ""
    if not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"{field} must be a scalar text-compatible value")
    result = str(value).strip()
    if required and not result:
        raise ValueError(f"{field} must be non-empty")
    return result


@dataclass(frozen=True)
class EvidenceRecord:
    """One normalized observation with source and collection provenance."""

    evidence_id: str
    subject: str
    relation: str
    value: str
    unit: str
    source_name: str
    source_uri: str
    collected_at: str
    observed_at: str | None
    content_sha256: str

    def __post_init__(self) -> None:
        for field in ("evidence_id", "subject", "relation", "value",
                      "source_name", "source_uri"):
            if not getattr(self, field).strip():
                raise ValueError(f"{field} must be non-empty")
        _timestamp(self.collected_at, "collected_at")
        if self.observed_at is not None:
            _timestamp(self.observed_at, "observed_at")
        if len(self.content_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.content_sha256
        ):
            raise ValueError("content_sha256 must be a lowercase SHA-256 digest")


@dataclass(frozen=True)
class EvidenceReview:
    """Human review event; importing evidence never marks it as verified."""

    evidence_id: str
    decision: Literal["accepted", "rejected"]
    reviewer: str
    reviewed_at: str
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_id.strip() or not self.reviewer.strip():
            raise ValueError("evidence_id and reviewer must be non-empty")
        if self.decision not in ("accepted", "rejected"):
            raise ValueError("decision must be accepted or rejected")
        _timestamp(self.reviewed_at, "reviewed_at")


def _normalize(row: Mapping[str, object]) -> EvidenceRecord:
    unknown = set(row) - _ALLOWED
    missing = _REQUIRED - set(row)
    if unknown:
        raise ValueError(f"unknown evidence fields: {sorted(unknown)}")
    if missing:
        raise ValueError(f"missing evidence fields: {sorted(missing)}")

    normalized = {
        "subject": _text(row, "subject"),
        "relation": _text(row, "relation"),
        "value": _text(row, "value"),
        "unit": _text(row, "unit", required=False),
        "source_name": _text(row, "source_name"),
        "source_uri": _text(row, "source_uri"),
        "collected_at": _timestamp(_text(row, "collected_at"), "collected_at"),
        "observed_at": (
            _timestamp(_text(row, "observed_at"), "observed_at")
            if row.get("observed_at") not in (None, "") else None
        ),
    }
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    supplied_id = _text(row, "evidence_id", required=False)
    evidence_id = supplied_id or f"sha256:{digest}"
    return EvidenceRecord(
        evidence_id=evidence_id,
        content_sha256=digest,
        **normalized,
    )


def _check_size(payload: str) -> None:
    if not isinstance(payload, str):
        raise TypeError("import payload must be text")
    if len(payload.encode("utf-8")) > MAX_IMPORT_BYTES:
        raise ValueError(f"import exceeds {MAX_IMPORT_BYTES} byte limit")


def parse_jsonl(payload: str) -> tuple[EvidenceRecord, ...]:
    """Parse bounded JSON Lines; each line must be one evidence object."""
    _check_size(payload)
    records: list[EvidenceRecord] = []
    for line_number, line in enumerate(payload.splitlines(), start=1):
        if not line.strip():
            continue
        if len(records) >= MAX_IMPORT_RECORDS:
            raise ValueError(f"import exceeds {MAX_IMPORT_RECORDS} record limit")
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_number}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"line {line_number} must contain a JSON object")
        try:
            records.append(_normalize(item))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid evidence on line {line_number}: {exc}") from exc
    if not records:
        raise ValueError("import contains no evidence records")
    _ensure_unique(records)
    return tuple(records)


def parse_csv(payload: str) -> tuple[EvidenceRecord, ...]:
    """Parse bounded CSV with the documented evidence column names."""
    _check_size(payload)
    reader = csv.DictReader(io.StringIO(payload))
    if reader.fieldnames is None:
        raise ValueError("CSV must include a header row")
    if set(reader.fieldnames) - _ALLOWED or not _REQUIRED.issubset(reader.fieldnames):
        raise ValueError(
            f"CSV headers must include {sorted(_REQUIRED)} and may include "
            f"{sorted(_OPTIONAL)}"
        )
    records: list[EvidenceRecord] = []
    for line_number, row in enumerate(reader, start=2):
        if len(records) >= MAX_IMPORT_RECORDS:
            raise ValueError(f"import exceeds {MAX_IMPORT_RECORDS} record limit")
        try:
            records.append(_normalize(row))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid evidence on line {line_number}: {exc}") from exc
    if not records:
        raise ValueError("import contains no evidence records")
    _ensure_unique(records)
    return tuple(records)


def _ensure_unique(records: Iterable[EvidenceRecord]) -> None:
    ids = [record.evidence_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("evidence_id values must be unique within an import")


class EvidenceLedger:
    """In-memory append-only evidence and review ledger."""

    def __init__(self) -> None:
        self._records: list[EvidenceRecord] = []
        self._reviews: list[EvidenceReview] = []

    def add_many(self, records: Iterable[EvidenceRecord]) -> int:
        batch = tuple(records)
        if any(not isinstance(item, EvidenceRecord) for item in batch):
            raise TypeError("ledger accepts EvidenceRecord instances only")
        _ensure_unique(batch)
        known = {item.evidence_id for item in self._records}
        duplicates = known.intersection(item.evidence_id for item in batch)
        if duplicates:
            raise ValueError(f"evidence already exists: {sorted(duplicates)}")
        self._records.extend(batch)
        return len(batch)

    def review(self, event: EvidenceReview) -> None:
        if not isinstance(event, EvidenceReview):
            raise TypeError("review must be an EvidenceReview")
        if event.evidence_id not in {item.evidence_id for item in self._records}:
            raise ValueError("cannot review unknown evidence")
        self._reviews.append(event)

    def records(self) -> tuple[EvidenceRecord, ...]:
        return tuple(self._records)

    def reviews_for(self, evidence_id: str) -> tuple[EvidenceReview, ...]:
        return tuple(item for item in self._reviews if item.evidence_id == evidence_id)

    def status_for(self, evidence_id: str) -> Literal["pending", "accepted", "rejected"]:
        if evidence_id not in {item.evidence_id for item in self._records}:
            raise KeyError(evidence_id)
        reviews = self.reviews_for(evidence_id)
        return reviews[-1].decision if reviews else "pending"

    def __len__(self) -> int:
        return len(self._records)
