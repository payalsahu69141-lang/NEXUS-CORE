"""End-to-end, provenance- and review-gated weather baseline experiment.

This composes evidence integrity checks, chronological dataset construction,
and the persistence baseline. It does not fetch data or train model weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from typing import Iterable, Sequence

from .evidence_ingestion import EvidenceRecord, EvidenceReview
from .weather_baseline import TemperaturePersistenceReport, evaluate_temperature_persistence
from .weather_dataset_gate import build_verified_weather_dataset


@dataclass(frozen=True)
class WeatherExperimentReport:
    """Auditable summary of one deterministic weather baseline evaluation."""

    experiment_fingerprint: str
    imported_evidence_count: int
    review_event_count: int
    accepted_evidence_count: int
    dataset_example_count: int
    training_example_count: int
    validation_example_count: int
    test_example_count: int
    excluded_pending: int
    excluded_rejected: int
    excluded_unsupported: int
    provenance_verified_hash_count: int
    provenance_hash_mismatch_count: int
    baseline: TemperaturePersistenceReport


def run_weather_experiment(
    records: Sequence[EvidenceRecord],
    reviews: Iterable[EvidenceReview],
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> WeatherExperimentReport:
    """Build an integrity-checked reviewed dataset and evaluate persistence.

    The fingerprint covers normalized evidence and review-event history, plus
    split fractions. It identifies inputs; it does not certify source
    authenticity or observation truth.
    """
    evidence = tuple(records)
    review_events = tuple(reviews)
    if any(not isinstance(item, EvidenceRecord) for item in evidence):
        raise TypeError("records must contain EvidenceRecord instances")
    if any(not isinstance(item, EvidenceReview) for item in review_events):
        raise TypeError("reviews must contain EvidenceReview instances")

    manifest = {
        "records": [
            {
                "evidence_id": item.evidence_id,
                "content_sha256": item.content_sha256,
                "subject": item.subject,
                "relation": item.relation,
                "value": item.value,
                "unit": item.unit,
                "source_name": item.source_name,
                "source_uri": item.source_uri,
                "collected_at": item.collected_at,
                "observed_at": item.observed_at,
            }
            for item in evidence
        ],
        "reviews": [
            {
                "evidence_id": item.evidence_id,
                "decision": item.decision,
                "reviewer": item.reviewer,
                "reviewed_at": item.reviewed_at,
                "notes": item.notes,
            }
            for item in review_events
        ],
        "split_fractions": [train_fraction, validation_fraction, test_fraction],
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    verified = build_verified_weather_dataset(
        evidence,
        review_events,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
    )
    dataset = verified.dataset
    baseline = evaluate_temperature_persistence(dataset)

    latest: dict[str, EvidenceReview] = {}
    for event in review_events:
        previous = latest.get(event.evidence_id)
        event_time = datetime.fromisoformat(event.reviewed_at.replace("Z", "+00:00"))
        previous_time = (
            datetime.fromisoformat(previous.reviewed_at.replace("Z", "+00:00"))
            if previous is not None else None
        )
        if previous_time is None or event_time > previous_time:
            latest[event.evidence_id] = event
    accepted_count = sum(
        1 for item in evidence
        if latest.get(item.evidence_id) is not None
        and latest[item.evidence_id].decision == "accepted"
    )

    return WeatherExperimentReport(
        experiment_fingerprint=fingerprint,
        imported_evidence_count=len(evidence),
        review_event_count=len(review_events),
        accepted_evidence_count=accepted_count,
        dataset_example_count=dataset.total_examples,
        training_example_count=len(dataset.training),
        validation_example_count=len(dataset.validation),
        test_example_count=len(dataset.test),
        excluded_pending=dataset.excluded_pending,
        excluded_rejected=dataset.excluded_rejected,
        excluded_unsupported=dataset.excluded_unsupported,
        provenance_verified_hash_count=verified.provenance.verified_hash_count,
        provenance_hash_mismatch_count=verified.provenance.hash_mismatch_count,
        baseline=baseline,
    )
