"""Persistent append-only JSONL storage for human weather review events.

The store records review decisions, not evidence truth. It is intentionally
single-writer and local-file based; callers provide the evidence IDs that may
be reviewed.
"""
from __future__ import annotations

from pathlib import Path
import json
import os
from typing import Iterable

from .evidence_ingestion import EvidenceReview

MAX_REVIEW_STORE_BYTES = 5 * 1024 * 1024
MAX_REVIEW_EVENTS = 10_000
_FIELDS = {"evidence_id", "decision", "reviewer", "reviewed_at", "notes"}


class JsonlWeatherReviewStore:
    """Append-only review-event store with bounded, validated JSONL reads."""

    def __init__(self, path: str | Path, *, known_evidence_ids: Iterable[str]) -> None:
        self.path = Path(path)
        self._known_ids = frozenset(known_evidence_ids)
        if any(not isinstance(item, str) or not item.strip() for item in self._known_ids):
            raise ValueError("known evidence IDs must be non-empty strings")

    def read_all(self) -> tuple[EvidenceReview, ...]:
        if not self.path.exists():
            return ()
        size = self.path.stat().st_size
        if size > MAX_REVIEW_STORE_BYTES:
            raise ValueError("review store exceeds byte limit")
        content = self.path.read_text(encoding="utf-8")
        events: list[EvidenceReview] = []
        for line_number, line in enumerate(content.splitlines(), start=1):
            if not line.strip():
                continue
            if len(events) >= MAX_REVIEW_EVENTS:
                raise ValueError("review store exceeds event limit")
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid review JSON on line {line_number}") from exc
            if not isinstance(item, dict) or set(item) != _FIELDS:
                raise ValueError(f"review line {line_number} has invalid fields")
            try:
                event = EvidenceReview(**item)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid review event on line {line_number}: {exc}") from exc
            if event.evidence_id not in self._known_ids:
                raise ValueError(f"review line {line_number} references unknown evidence")
            events.append(event)
        return tuple(events)

    def append(self, event: EvidenceReview) -> int:
        """Durably append one review event; return total event count."""
        if not isinstance(event, EvidenceReview):
            raise TypeError("event must be an EvidenceReview")
        if event.evidence_id not in self._known_ids:
            raise ValueError("cannot review unknown evidence")
        current = self.read_all()
        if len(current) >= MAX_REVIEW_EVENTS:
            raise ValueError("review store exceeds event limit")
        encoded = json.dumps(
            {
                "evidence_id": event.evidence_id,
                "decision": event.decision,
                "reviewer": event.reviewer,
                "reviewed_at": event.reviewed_at,
                "notes": event.notes,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ) + "\n"
        existing_size = self.path.stat().st_size if self.path.exists() else 0
        if existing_size + len(encoded.encode("utf-8")) > MAX_REVIEW_STORE_BYTES:
            raise ValueError("review store exceeds byte limit")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        return len(current) + 1
