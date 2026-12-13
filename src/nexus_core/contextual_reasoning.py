"""Transparent, context-aware synthesis of temporally valid evidence.

Scores are ranking heuristics, not probabilities or truth guarantees. The
engine reports competing hypotheses rather than silently selecting a winner.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Mapping

from .temporal_knowledge import TemporalKnowledgeBase


@dataclass(frozen=True)
class ContextualEvidence:
    evidence_id: str
    context_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.evidence_id.strip():
            raise ValueError("evidence_id must be non-empty")
        if any(not tag.strip() for tag in self.context_tags):
            raise ValueError("context tags must be non-empty")
        if len(set(self.context_tags)) != len(self.context_tags):
            raise ValueError("context tags must be unique")


@dataclass(frozen=True)
class HypothesisAssessment:
    proposed_value: str
    evidence_count: int
    verified_count: int
    mean_support_score: float
    mean_context_match: float
    evidence_ids: tuple[str, ...]
    sources: tuple[str, ...]


@dataclass(frozen=True)
class ContextualReasoningReport:
    subject: str
    relation: str
    as_of: datetime
    candidates: tuple[HypothesisAssessment, ...]
    inactive_or_superseded: int
    context_mismatches: int
    conclusion_status: str
    requires_review: bool


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def reason_over_temporal_evidence(
    knowledge: TemporalKnowledgeBase,
    *,
    subject: str,
    relation: str,
    as_of: datetime,
    context_tags: Iterable[str] = (),
    evidence_contexts: Iterable[ContextualEvidence] = (),
) -> ContextualReasoningReport:
    """Group active claims into hypotheses and expose transparent evidence scores.

    Per-record score = claim confidence × verification factor × Jaccard context
    match. Unverified evidence receives a 0.5 factor. The aggregate is a mean,
    not a calibrated probability. Missing context metadata is not treated as
    matching a non-empty query context.
    """
    if not subject.strip() or not relation.strip():
        raise ValueError("subject and relation must be non-empty")
    query_tags = tuple(context_tags)
    if any(not tag.strip() for tag in query_tags) or len(set(query_tags)) != len(query_tags):
        raise ValueError("context tags must be non-empty and unique")
    context_map: dict[str, set[str]] = {}
    for item in evidence_contexts:
        if not isinstance(item, ContextualEvidence):
            raise TypeError("evidence_contexts must contain ContextualEvidence records")
        if item.evidence_id in context_map:
            raise ValueError(f"duplicate context metadata: {item.evidence_id}")
        context_map[item.evidence_id] = set(item.context_tags)

    views = knowledge.view_at(subject, relation, as_of)
    inactive = sum(not view.active or bool(view.superseded_by) for view in views)
    grouped: dict[str, list[tuple[float, float, str, str, bool]]] = {}
    mismatches = 0
    for view in views:
        record = view.record
        if not view.active or view.superseded_by:
            continue
        record_tags = context_map.get(record.evidence_id, set())
        match = _jaccard(set(query_tags), record_tags)
        if query_tags and not record_tags:
            match = 0.0
        if match <= 0.0:
            mismatches += 1
            continue
        verification_factor = 1.0 if record.claim.verified else 0.5
        score = record.claim.confidence * verification_factor * match
        grouped.setdefault(record.claim.object, []).append(
            (score, match, record.evidence_id, record.claim.source, record.claim.verified)
        )

    candidates: list[HypothesisAssessment] = []
    for value, records in grouped.items():
        count = len(records)
        candidates.append(HypothesisAssessment(
            proposed_value=value,
            evidence_count=count,
            verified_count=sum(item[4] for item in records),
            mean_support_score=sum(item[0] for item in records) / count,
            mean_context_match=sum(item[1] for item in records) / count,
            evidence_ids=tuple(sorted(item[2] for item in records)),
            sources=tuple(sorted({item[3] for item in records})),
        ))
    candidates.sort(key=lambda item: (-item.mean_support_score, item.proposed_value))
    if not candidates:
        status = "no_relevant_evidence"
    elif len(candidates) > 1:
        status = "competing_hypotheses"
    else:
        status = "single_hypothesis_requires_validation"
    requires_review = (
        status != "single_hypothesis_requires_validation"
        or any(item.verified_count < item.evidence_count for item in candidates)
    )
    return ContextualReasoningReport(
        subject=subject, relation=relation, as_of=as_of,
        candidates=tuple(candidates), inactive_or_superseded=inactive,
        context_mismatches=mismatches, conclusion_status=status,
        requires_review=requires_review,
    )
