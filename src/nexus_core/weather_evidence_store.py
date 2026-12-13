"""Persistent append-only JSONL storage for normalized weather evidence.

The store persists provenance-bearing records without changing their pending
review status. It is local-file based and intended for a single writer.
"""
from __future__ import annotations

from pathlib import Path
import json
import os
from typing import Iterable

from .evidence_ingestion import EvidenceRecord

MAX_EVIDENCE_STORE_BYTES = 5 * 1024 * 1024
MAX_EVIDENCE_RECORDS = 10_000
_FIELDS = {
    "evidence_id", "subject", "relation", "value", "unit", "source_name",
    "source_uri", "collected_at", "observed_at", "content_sha256",
}


def _serialize(record: EvidenceRecord) -> str:
    return json.dumps(
        {field: getattr(record, field) for field in sorted(_FIELDS)},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ) + "\n"


class JsonlWeatherEvidenceStore:
    """Append-only evidence store with bounded, validated JSONL reads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def read_all(self) -> tuple[EvidenceRecord, ...]:
        if not self.path.exists():
            return ()
        if self.path.stat().st_size > MAX_EVIDENCE_STORE_BYTES:
            raise ValueError("evidence store exceeds byte limit")
        content = self.path.read_text(encoding="utf-8")
        records: list[EvidenceRecord] = []
        seen: set[str] = set()
        for line_number, line in enumerate(content.splitlines(), start=1):
            if not line.strip():
                continue
            if len(records) >= MAX_EVIDENCE_RECORDS:
                raise ValueError("evidence store exceeds record limit")
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid evidence JSON on line {line_number}") from exc
            if not isinstance(item, dict) or set(item) != _FIELDS:
                raise ValueError(f"evidence line {line_number} has invalid fields")
            try:
                record = EvidenceRecord(**item)
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"invalid evidence record on line {line_number}: {exc}") from exc
            if record.evidence_id in seen:
                raise ValueError(f"duplicate evidence ID on line {line_number}")
            seen.add(record.evidence_id)
            records.append(record)
        return tuple(records)

    def append(self, record: EvidenceRecord) -> int:
        """Append one new evidence record durably and return the total count."""
        return self.append_many((record,))

    def append_many(self, records: Iterable[EvidenceRecord]) -> int:
        """Append a validated batch in one write; reject duplicates before writing."""
        batch = tuple(records)
        if not batch:
            raise ValueError("evidence batch must not be empty")
        if any(not isinstance(item, EvidenceRecord) for item in batch):
            raise TypeError("store accepts EvidenceRecord instances only")
        batch_ids = [item.evidence_id for item in batch]
        if len(batch_ids) != len(set(batch_ids)):
            raise ValueError("evidence IDs must be unique within the batch")

        current = self.read_all()
        known_ids = {item.evidence_id for item in current}
        duplicates = known_ids.intersection(batch_ids)
        if duplicates:
            raise ValueError(f"evidence already exists: {sorted(duplicates)}")
        if len(current) + len(batch) > MAX_EVIDENCE_RECORDS:
            raise ValueError("evidence store exceeds record limit")

        encoded = "".join(_serialize(item) for item in batch)
        existing_size = self.path.stat().st_size if self.path.exists() else 0
        if existing_size + len(encoded.encode("utf-8")) > MAX_EVIDENCE_STORE_BYTES:
            raise ValueError("evidence store exceeds byte limit")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        return len(current) + len(batch)
