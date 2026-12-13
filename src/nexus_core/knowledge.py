"""Small provenance-aware knowledge store for UEL.

Claims are retained as evidence records; contradictory claims are not silently
overwritten. This is a structured store, not an autonomous fact verifier.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Claim:
    subject: str
    relation: str
    object: str
    source: str
    confidence: float
    verified: bool = False

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (self.subject, self.relation, self.object, self.source)):
            raise ValueError("claim fields and source must be non-empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


class KnowledgeGraph:
    """Append-only claim collection with explicit contradiction lookup."""

    def __init__(self, claims: Iterable[Claim] = ()) -> None:
        self._claims: list[Claim] = []
        for claim in claims:
            self.add(claim)

    def add(self, claim: Claim) -> None:
        if not isinstance(claim, Claim):
            raise TypeError("only Claim instances can be added")
        self._claims.append(claim)

    def claims_for(self, subject: str, relation: str | None = None) -> tuple[Claim, ...]:
        return tuple(
            claim for claim in self._claims
            if claim.subject == subject and (relation is None or claim.relation == relation)
        )

    def contradictions_for(self, subject: str, relation: str) -> tuple[tuple[Claim, Claim], ...]:
        claims = self.claims_for(subject, relation)
        pairs: list[tuple[Claim, Claim]] = []
        for index, left in enumerate(claims):
            for right in claims[index + 1:]:
                if left.object != right.object:
                    pairs.append((left, right))
        return tuple(pairs)

    def verified_claims(self) -> tuple[Claim, ...]:
        return tuple(claim for claim in self._claims if claim.verified)

    def __len__(self) -> int:
        return len(self._claims)
