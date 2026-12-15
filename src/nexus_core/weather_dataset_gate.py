"""Integrity-gated, human-review-gated weather dataset preparation.

This wrapper audits stored content hashes before delegating to the existing
chronological dataset builder. It does not make review decisions or train.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .evidence_ingestion import EvidenceRecord, EvidenceReview
from .provenance_audit import EvidenceProvenanceReport, audit_evidence_provenance
from .weather_dataset import WeatherDatasetSplits, build_weather_dataset


@dataclass(frozen=True)
class VerifiedWeatherDataset:
    provenance: EvidenceProvenanceReport
    dataset: WeatherDatasetSplits


def _review_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("reviewed_at must include a timezone")
    return parsed


def build_verified_weather_dataset(
    records: tuple[EvidenceRecord, ...] | list[EvidenceRecord],
    reviews: tuple[EvidenceReview, ...] | list[EvidenceReview],
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> VerifiedWeatherDataset:
    """Require valid content hashes and human review before dataset creation.

    Review events are ordered by their timezone-aware reviewed_at timestamps,
    rather than trusting caller list order. Conflicting decisions at the same
    timestamp are rejected as ambiguous. Pending/rejected records remain
    excluded by the underlying dataset builder.
    """
    record_batch = tuple(records)
    review_batch = tuple(reviews)
    if any(not isinstance(item, EvidenceReview) for item in review_batch):
        raise TypeError("reviews must contain EvidenceReview instances")

    provenance = audit_evidence_provenance(record_batch)
    if provenance.hash_mismatch_count:
        raise ValueError(
            "provenance integrity gate failed: "
            f"{provenance.hash_mismatch_count} content hash mismatch(es)"
        )

    by_id: dict[str, list[EvidenceReview]] = {}
    for event in review_batch:
        by_id.setdefault(event.evidence_id, []).append(event)

    ordered_reviews: list[EvidenceReview] = []
    for evidence_id, events in by_id.items():
        chronological = sorted(events, key=lambda event: _review_time(event.reviewed_at))
        for previous, current in zip(chronological, chronological[1:]):
            if (
                _review_time(previous.reviewed_at) == _review_time(current.reviewed_at)
                and previous.decision != current.decision
            ):
                raise ValueError(
                    f"conflicting review decisions share a timestamp for {evidence_id}"
                )
        ordered_reviews.extend(chronological)

    dataset = build_weather_dataset(
        record_batch,
        ordered_reviews,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
    )
    return VerifiedWeatherDataset(provenance=provenance, dataset=dataset)
