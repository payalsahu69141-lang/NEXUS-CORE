"""Persistent, review-gated workflow for real-world weather experiments.

This orchestration layer connects explicit archive downloads or caller-supplied
imports, append-only evidence and review stores, and the deterministic weather
experiment runner. It never automatically accepts evidence or updates weights.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .evidence_ingestion import (
    EvidenceRecord,
    EvidenceReview,
    parse_csv,
    parse_jsonl,
)
from .open_meteo_adapter import parse_open_meteo_hourly
from .open_meteo_client import fetch_open_meteo_archive
from .weather_evidence_store import JsonlWeatherEvidenceStore
from .weather_experiment import WeatherExperimentReport, run_weather_experiment
from .weather_quality import WeatherSourceFreshness, assess_source_freshness
from .weather_review_store import JsonlWeatherReviewStore


class PersistentWeatherWorkflow:
    """Coordinate persistent weather evidence, human reviews, and evaluation.

    The two stores are local JSONL files and are intended for a single writer.
    Keep both files together in backups. A review is an auditable human decision,
    not independent proof that the underlying observation is true.
    """

    def __init__(
        self,
        evidence_path: str | Path,
        review_path: str | Path,
    ) -> None:
        self.evidence_store = JsonlWeatherEvidenceStore(evidence_path)
        self.review_path = Path(review_path)

    def records(self) -> tuple[EvidenceRecord, ...]:
        """Load all persisted evidence in insertion order."""
        return self.evidence_store.read_all()

    def reviews(self) -> tuple[EvidenceReview, ...]:
        """Load review history after validating references against stored evidence."""
        records = self.records()
        store = JsonlWeatherReviewStore(
            self.review_path,
            known_evidence_ids=(item.evidence_id for item in records),
        )
        return store.read_all()

    def assess_freshness(
        self,
        *,
        source_updated_at: str,
        fetched_at: str,
        max_age_seconds: float,
    ) -> WeatherSourceFreshness:
        """Return a report-only freshness assessment for a source snapshot.

        The caller must supply the actual data snapshot update time. Collection
        time and observation time are not substitutes. This diagnostic does not
        block imports, change review status, or establish source accuracy.
        """
        return assess_source_freshness(
            source_updated_at,
            fetched_at,
            max_age_seconds=max_age_seconds,
        )

    def import_records(self, records: Iterable[EvidenceRecord]) -> int:
        """Persist normalized records without changing their pending status."""
        return self.evidence_store.append_many(tuple(records))

    def import_jsonl(self, payload: str) -> int:
        """Parse and persist caller-supplied evidence JSONL."""
        return self.import_records(parse_jsonl(payload))

    def import_csv(self, payload: str) -> int:
        """Parse and persist caller-supplied evidence CSV."""
        return self.import_records(parse_csv(payload))

    def import_open_meteo(
        self,
        payload: str,
        *,
        source_uri: str,
        collected_at: str,
    ) -> int:
        """Persist caller-supplied Open-Meteo archive JSON as pending evidence."""
        records = parse_open_meteo_hourly(
            payload,
            source_uri=source_uri,
            collected_at=collected_at,
        )
        return self.import_records(records)

    def fetch_and_import_open_meteo(
        self,
        latitude: float,
        longitude: float,
        start_date: str,
        end_date: str,
        *,
        timeout_seconds: float = 15.0,
    ) -> int:
        """Explicitly fetch a bounded archive range and persist it as pending.

        This is the only workflow method that performs network access. It uses
        a fixed Open-Meteo endpoint and never accepts a caller-provided URL.
        """
        response = fetch_open_meteo_archive(
            latitude,
            longitude,
            start_date,
            end_date,
            timeout_seconds=timeout_seconds,
        )
        return self.import_open_meteo(
            response.payload,
            source_uri=response.source_uri,
            collected_at=response.collected_at,
        )

    def pending_records(self) -> tuple[EvidenceRecord, ...]:
        """Return records with no human review event yet."""
        latest: dict[str, EvidenceReview] = {}
        for event in self.reviews():
            latest[event.evidence_id] = event
        return tuple(
            record for record in self.records()
            if record.evidence_id not in latest
        )

    def review_evidence(
        self,
        evidence_id: str,
        *,
        decision: str,
        reviewer: str,
        reviewed_at: str,
        notes: str = "",
    ) -> int:
        """Append an explicit human review event for a stored evidence ID."""
        records = self.records()
        store = JsonlWeatherReviewStore(
            self.review_path,
            known_evidence_ids=(item.evidence_id for item in records),
        )
        event = EvidenceReview(
            evidence_id=evidence_id,
            decision=decision,
            reviewer=reviewer,
            reviewed_at=reviewed_at,
            notes=notes,
        )
        return store.append(event)

    def run_experiment(self) -> WeatherExperimentReport:
        """Run the review-gated chronological baseline experiment."""
        return run_weather_experiment(self.records(), self.reviews())
