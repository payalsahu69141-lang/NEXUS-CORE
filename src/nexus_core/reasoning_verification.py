"""Evidence-linked evaluation of explicit hypotheses.

This module classifies reviewed observations as supporting or conflicting with
a hypothesis. It does not establish objective truth or verify reviewer identity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class VerificationEvidence:
    hypothesis_id: str
    expected_value: str
    observed_value: str
    evidence_id: str
    source: str
    independently_reviewed: bool = False

    def __post_init__(self) -> None:
        for field_name in ("hypothesis_id", "expected_value", "observed_value", "evidence_id", "source"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True)
class HypothesisVerification:
    hypothesis_id: str
    status: str
    reviewed_count: int
    supporting_count: int
    conflicting_count: int
    distinct_sources: int
    excluded_unreviewed: int
    supporting_evidence_ids: tuple[str, ...]
    conflicting_evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class VerificationReport:
    results: tuple[HypothesisVerification, ...]
    total_evidence: int
    excluded_unreviewed: int


def _canonical(value: str) -> str:
    return " ".join(value.casefold().split())


def verify_hypotheses(
    evidence: Iterable[VerificationEvidence],
    *,
    min_reviewed_evidence: int = 2,
    min_distinct_sources: int = 2,
) -> VerificationReport:
    """Classify each hypothesis from independently reviewed comparisons.

    Status is 'supported' or 'refuted' only when the reviewed evidence meets
    both coverage thresholds and is unanimous. Mixed results are 'conflicted';
    insufficient coverage is 'inconclusive'. These are evidence classifications,
    not truth guarantees. The review flag is caller-supplied.
    """
    if min_reviewed_evidence < 1 or min_distinct_sources < 1:
        raise ValueError("minimum evidence and source thresholds must be positive")

    records = tuple(evidence)
    if not records:
        raise ValueError("at least one evidence record is required")
    seen_ids: set[str] = set()
    grouped: dict[str, list[VerificationEvidence]] = {}
    excluded_by_hypothesis: dict[str, int] = {}
    for item in records:
        if not isinstance(item, VerificationEvidence):
            raise TypeError("evidence must contain VerificationEvidence records")
        if item.evidence_id in seen_ids:
            raise ValueError(f"duplicate evidence_id: {item.evidence_id}")
        seen_ids.add(item.evidence_id)
        grouped.setdefault(item.hypothesis_id, [])
        if item.independently_reviewed:
            grouped[item.hypothesis_id].append(item)
        else:
            excluded_by_hypothesis[item.hypothesis_id] = (
                excluded_by_hypothesis.get(item.hypothesis_id, 0) + 1
            )

    results: list[HypothesisVerification] = []
    for hypothesis_id, reviewed in sorted(grouped.items()):
        supporting = [item for item in reviewed if _canonical(item.expected_value) == _canonical(item.observed_value)]
        conflicting = [item for item in reviewed if _canonical(item.expected_value) != _canonical(item.observed_value)]
        source_count = len({item.source for item in reviewed})
        enough = len(reviewed) >= min_reviewed_evidence and source_count >= min_distinct_sources
        if supporting and conflicting:
            status = "conflicted"
        elif not enough:
            status = "inconclusive"
        elif supporting:
            status = "supported"
        elif conflicting:
            status = "refuted"
        else:
            status = "inconclusive"
        results.append(HypothesisVerification(
            hypothesis_id=hypothesis_id,
            status=status,
            reviewed_count=len(reviewed),
            supporting_count=len(supporting),
            conflicting_count=len(conflicting),
            distinct_sources=source_count,
            excluded_unreviewed=excluded_by_hypothesis.get(hypothesis_id, 0),
            supporting_evidence_ids=tuple(sorted(item.evidence_id for item in supporting)),
            conflicting_evidence_ids=tuple(sorted(item.evidence_id for item in conflicting)),
        ))

    return VerificationReport(
        results=tuple(results),
        total_evidence=len(records),
        excluded_unreviewed=sum(not item.independently_reviewed for item in records),
    )
