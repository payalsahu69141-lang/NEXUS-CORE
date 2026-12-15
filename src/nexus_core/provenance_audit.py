"""Report-only provenance audit for normalized evidence records.

The audit checks local record integrity and timestamp/URI metadata. It performs
no network requests, does not establish source truth, and never changes review
status or training eligibility.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from typing import Iterable
from urllib.parse import urlsplit

from .evidence_ingestion import EvidenceRecord


@dataclass(frozen=True)
class EvidenceProvenanceItem:
    evidence_id: str
    source_name: str
    source_uri: str
    uri_scheme: str
    uri_host: str
    uri_parse_error: bool
    collected_at: str
    observed_at: str | None
    observed_after_collection: bool
    content_hash_matches: bool


@dataclass(frozen=True)
class EvidenceProvenanceReport:
    total_records: int
    verified_hash_count: int
    hash_mismatch_count: int
    missing_observation_time_count: int
    observation_after_collection_count: int
    duplicate_content_hash_count: int
    records: tuple[EvidenceProvenanceItem, ...]


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("evidence timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


def _expected_digest(record: EvidenceRecord) -> str:
    normalized = {
        "subject": record.subject,
        "relation": record.relation,
        "value": record.value,
        "unit": record.unit,
        "source_name": record.source_name,
        "source_uri": record.source_uri,
        "collected_at": _parse_timestamp(record.collected_at).isoformat(),
        "observed_at": (
            _parse_timestamp(record.observed_at).isoformat()
            if record.observed_at is not None else None
        ),
    }
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def audit_evidence_provenance(
    records: Iterable[EvidenceRecord],
) -> EvidenceProvenanceReport:
    """Create a deterministic metadata/integrity report without changing data."""
    batch = tuple(records)
    if any(not isinstance(item, EvidenceRecord) for item in batch):
        raise TypeError("provenance audit accepts EvidenceRecord instances only")

    items: list[EvidenceProvenanceItem] = []
    digests: list[str] = []
    for record in batch:
        try:
            parsed_uri = urlsplit(record.source_uri)
            scheme = parsed_uri.scheme
            host = parsed_uri.hostname or ""
            uri_error = False
        except ValueError:
            scheme = ""
            host = ""
            uri_error = True

        collected = _parse_timestamp(record.collected_at)
        observed = (
            _parse_timestamp(record.observed_at)
            if record.observed_at is not None else None
        )
        matches = _expected_digest(record) == record.content_sha256
        digests.append(record.content_sha256)
        items.append(EvidenceProvenanceItem(
            evidence_id=record.evidence_id,
            source_name=record.source_name,
            source_uri=record.source_uri,
            uri_scheme=scheme,
            uri_host=host,
            uri_parse_error=uri_error,
            collected_at=record.collected_at,
            observed_at=record.observed_at,
            observed_after_collection=(
                observed > collected if observed is not None else False
            ),
            content_hash_matches=matches,
        ))

    counts = Counter(digests)
    duplicate_count = sum(count - 1 for count in counts.values() if count > 1)
    verified = sum(item.content_hash_matches for item in items)
    return EvidenceProvenanceReport(
        total_records=len(items),
        verified_hash_count=verified,
        hash_mismatch_count=len(items) - verified,
        missing_observation_time_count=sum(
            item.observed_at is None for item in items
        ),
        observation_after_collection_count=sum(
            item.observed_after_collection for item in items
        ),
        duplicate_content_hash_count=duplicate_count,
        records=tuple(items),
    )
