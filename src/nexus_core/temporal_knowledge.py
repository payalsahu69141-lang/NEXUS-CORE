"""Append-only temporal knowledge records with explicit validity intervals."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from .knowledge import Claim


def _require_aware(value: datetime, field: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be a timezone-aware datetime")


@dataclass(frozen=True)
class TemporalClaim:
    evidence_id: str
    claim: Claim
    recorded_at: datetime
    valid_from: datetime
    valid_until: datetime | None = None
    supersedes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.evidence_id.strip():
            raise ValueError("evidence_id must be non-empty")
        if not isinstance(self.claim, Claim):
            raise TypeError("claim must be a Claim")
        _require_aware(self.recorded_at, "recorded_at")
        _require_aware(self.valid_from, "valid_from")
        if self.valid_until is not None:
            _require_aware(self.valid_until, "valid_until")
            if self.valid_until <= self.valid_from:
                raise ValueError("valid_until must be later than valid_from")
        if len(set(self.supersedes)) != len(self.supersedes):
            raise ValueError("supersedes IDs must be unique")
        if self.evidence_id in self.supersedes:
            raise ValueError("a record cannot supersede itself")
        if any(not item.strip() for item in self.supersedes):
            raise ValueError("supersedes IDs must be non-empty")


@dataclass(frozen=True)
class TemporalKnowledgeView:
    record: TemporalClaim
    active: bool
    superseded_by: tuple[str, ...]


class TemporalKnowledgeBase:
    """Append-only temporal records; validity and recording time stay distinct."""

    def __init__(self, records: Iterable[TemporalClaim] = ()) -> None:
        self._records: list[TemporalClaim] = []
        for record in records:
            self.add(record)

    def add(self, record: TemporalClaim) -> None:
        if not isinstance(record, TemporalClaim):
            raise TypeError("only TemporalClaim records can be added")
        if any(item.evidence_id == record.evidence_id for item in self._records):
            raise ValueError(f"duplicate evidence_id: {record.evidence_id}")
        known_ids = {item.evidence_id for item in self._records}
        missing = set(record.supersedes) - known_ids
        if missing:
            raise ValueError(f"superseded evidence IDs must already exist: {sorted(missing)}")
        if any(
            item.evidence_id in record.supersedes and item.recorded_at > record.recorded_at
            for item in self._records
        ):
            raise ValueError("a record cannot supersede evidence recorded in its future")
        self._records.append(record)

    def history_for(self, subject: str, relation: str) -> tuple[TemporalClaim, ...]:
        return tuple(sorted(
            (
                item for item in self._records
                if item.claim.subject == subject and item.claim.relation == relation
            ),
            key=lambda item: (item.valid_from, item.recorded_at, item.evidence_id),
        ))

    def view_at(
        self, subject: str, relation: str, moment: datetime
    ) -> tuple[TemporalKnowledgeView, ...]:
        _require_aware(moment, "moment")
        relevant = self.history_for(subject, relation)
        visible = [item for item in relevant if item.recorded_at <= moment]
        result: list[TemporalKnowledgeView] = []
        for item in visible:
            superseders = tuple(sorted(
                other.evidence_id for other in visible
                if item.evidence_id in other.supersedes and other.valid_from <= moment
            ))
            active = item.valid_from <= moment and (
                item.valid_until is None or moment < item.valid_until
            )
            result.append(TemporalKnowledgeView(item, active, superseders))
        return tuple(result)

    def active_at(
        self, subject: str, relation: str, moment: datetime
    ) -> tuple[TemporalClaim, ...]:
        return tuple(
            view.record for view in self.view_at(subject, relation, moment)
            if view.active and not view.superseded_by
        )

    def __len__(self) -> int:
        return len(self._records)
