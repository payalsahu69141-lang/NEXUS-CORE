"""Evidence-audited source reliability summaries.

Only independently reviewed outcomes contribute to the score. Scores are
descriptive estimates, not guarantees that a source is truthful.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class SourceEvidence:
    source: str
    evidence_id: str
    reviewer: str
    outcome: str
    independently_reviewed: bool = False

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (
            self.source, self.evidence_id, self.reviewer
        )):
            raise ValueError("source, evidence_id and reviewer must be non-empty")
        if self.outcome not in {"supported", "refuted"}:
            raise ValueError("outcome must be 'supported' or 'refuted'")


@dataclass(frozen=True)
class SourceReliability:
    source: str
    reviewed_count: int
    supported_count: int
    refuted_count: int
    excluded_unreviewed: int
    posterior_mean: float
    wilson_lower_bound: float
    wilson_upper_bound: float


@dataclass(frozen=True)
class SourceReliabilityReport:
    sources: tuple[SourceReliability, ...]
    accepted_evidence: int
    excluded_unreviewed: int


def _wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 1.0
    proportion = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (proportion + z2 / (2.0 * total)) / denominator
    margin = (
        z * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z2 / (4.0 * total * total)
        ) / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def assess_source_reliability(
    evidence: Iterable[SourceEvidence],
) -> SourceReliabilityReport:
    """Summarize reviewed source outcomes using Beta(1,1) smoothing.

    Duplicate evidence IDs are rejected globally to prevent accidental
    double-counting. Unreviewed evidence is excluded from the estimate.
    """
    grouped: dict[str, list[SourceEvidence]] = {}
    unreviewed_by_source: dict[str, int] = {}
    seen_ids: set[str] = set()
    accepted = 0
    excluded = 0
    sources: set[str] = set()
    for item in evidence:
        if not isinstance(item, SourceEvidence):
            raise TypeError("source reliability accepts SourceEvidence records only")
        if item.evidence_id in seen_ids:
            raise ValueError(f"duplicate evidence_id: {item.evidence_id}")
        seen_ids.add(item.evidence_id)
        sources.add(item.source)
        if not item.independently_reviewed:
            excluded += 1
            unreviewed_by_source[item.source] = unreviewed_by_source.get(item.source, 0) + 1
            continue
        if item.reviewer == item.source:
            raise ValueError("source cannot independently review its own evidence")
        grouped.setdefault(item.source, []).append(item)
        accepted += 1

    results: list[SourceReliability] = []
    for source in sorted(sources):
        records = grouped.get(source, [])
        supported = sum(item.outcome == "supported" for item in records)
        refuted = sum(item.outcome == "refuted" for item in records)
        total = len(records)
        lower, upper = _wilson_interval(supported, total)
        results.append(SourceReliability(
            source=source, reviewed_count=total,
            supported_count=supported, refuted_count=refuted,
            excluded_unreviewed=unreviewed_by_source.get(source, 0),
            posterior_mean=(supported + 1.0) / (total + 2.0),
            wilson_lower_bound=lower, wilson_upper_bound=upper,
        ))

    return SourceReliabilityReport(
        sources=tuple(results), accepted_evidence=accepted,
        excluded_unreviewed=excluded,
    )
