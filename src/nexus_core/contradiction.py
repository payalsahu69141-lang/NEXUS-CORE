"""Conservative contradiction triage for immutable knowledge claims.

The resolver classifies conflicts for review. It never selects a winner,
changes verification status, or removes a claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

from .knowledge import Claim


@dataclass(frozen=True)
class ConflictCase:
    subject: str
    relation: str
    claims: tuple[Claim, ...]
    category: str
    distinct_sources: int
    confidence_spread: float
    recommended_review: str


@dataclass(frozen=True)
class ConflictReport:
    cases: tuple[ConflictCase, ...]
    claim_count: int
    conflict_group_count: int


def analyze_conflicts(
    claims: Iterable[Claim],
    *,
    confidence_gap: float = 0.25,
) -> ConflictReport:
    """Group incompatible objects and classify evidence disagreement.

    Categories are triage labels, not truth judgments:
    - competing_verified_claims
    - verification_disagreement
    - competing_unverified_claims
    - confidence_disagreement
    """
    if not 0.0 <= confidence_gap <= 1.0:
        raise ValueError("confidence_gap must be between 0 and 1")

    grouped: dict[tuple[str, str], list[Claim]] = {}
    count = 0
    for claim in claims:
        if not isinstance(claim, Claim):
            raise TypeError("conflict analysis accepts Claim instances only")
        grouped.setdefault((claim.subject, claim.relation), []).append(claim)
        count += 1

    cases: list[ConflictCase] = []
    for (subject, relation), group in sorted(grouped.items()):
        objects = {claim.object for claim in group}
        if len(objects) < 2:
            continue
        ordered = tuple(group)
        verified_states = {claim.verified for claim in ordered}
        spread = max(claim.confidence for claim in ordered) - min(
            claim.confidence for claim in ordered
        )
        if len(verified_states) > 1:
            category = "verification_disagreement"
            review = "Check verification evidence and provenance for each claim."
        elif True in verified_states:
            category = "competing_verified_claims"
            review = "Seek independent evidence or a controlled test; do not auto-select."
        elif spread >= confidence_gap:
            category = "confidence_disagreement"
            review = "Audit confidence assignment and source quality; verification is still absent."
        else:
            category = "competing_unverified_claims"
            review = "Gather independent evidence before verification."

        cases.append(ConflictCase(
            subject=subject,
            relation=relation,
            claims=ordered,
            category=category,
            distinct_sources=len({claim.source for claim in ordered}),
            confidence_spread=spread,
            recommended_review=review,
        ))

    return ConflictReport(
        cases=tuple(cases),
        claim_count=count,
        conflict_group_count=len(cases),
    )
