from datetime import datetime, timezone

import pytest

from nexus_core.knowledge import Claim
from nexus_core.temporal_knowledge import TemporalClaim, TemporalKnowledgeBase
from nexus_core.contextual_reasoning import (
    ContextualEvidence,
    reason_over_temporal_evidence,
)


NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def temporal(eid, value, confidence=0.8, verified=True, supersedes=()):
    return TemporalClaim(
        evidence_id=eid,
        claim=Claim("road", "condition", value, f"source-{eid}", confidence, verified),
        recorded_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        valid_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
        supersedes=tuple(supersedes),
    )


def test_context_match_ranks_hypotheses_without_declaring_truth():
    base = TemporalKnowledgeBase([
        temporal("a", "clear", 0.9),
        temporal("b", "blocked", 0.8),
    ])
    report = reason_over_temporal_evidence(
        base, subject="road", relation="condition", as_of=NOW,
        context_tags=("rain", "night"),
        evidence_contexts=(
            ContextualEvidence("a", ("rain", "night")),
            ContextualEvidence("b", ("sunny", "day")),
        ),
    )
    assert [item.proposed_value for item in report.candidates] == ["clear"]
    assert report.candidates[0].mean_support_score == pytest.approx(0.9)
    assert report.context_mismatches == 1
    assert report.conclusion_status == "single_hypothesis_requires_validation"


def test_conflicting_relevant_claims_are_reported_not_auto_resolved():
    base = TemporalKnowledgeBase([temporal("a", "clear"), temporal("b", "blocked")])
    report = reason_over_temporal_evidence(
        base, subject="road", relation="condition", as_of=NOW,
        context_tags=("rain",),
        evidence_contexts=(ContextualEvidence("a", ("rain",)), ContextualEvidence("b", ("rain",))),
    )
    assert report.conclusion_status == "competing_hypotheses"
    assert report.requires_review is True
    assert len(report.candidates) == 2


def test_unverified_evidence_is_downweighted_and_requires_review():
    base = TemporalKnowledgeBase([temporal("a", "clear", 0.8, verified=False)])
    report = reason_over_temporal_evidence(
        base, subject="road", relation="condition", as_of=NOW,
        evidence_contexts=(ContextualEvidence("a"),),
    )
    assert report.candidates[0].mean_support_score == pytest.approx(0.4)
    assert report.requires_review is True


def test_expired_and_superseded_evidence_is_not_scored():
    old = TemporalClaim(
        "old", Claim("road", "condition", "clear", "source-old", 0.9, True),
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        supersedes=(),
    )
    new = TemporalClaim(
        "new", Claim("road", "condition", "blocked", "source-new", 0.8, True),
        datetime(2026, 2, 1, tzinfo=timezone.utc),
        datetime(2026, 2, 1, tzinfo=timezone.utc),
        supersedes=("old",),
    )
    base = TemporalKnowledgeBase([old, new])
    report = reason_over_temporal_evidence(
        base, subject="road", relation="condition", as_of=NOW,
    )
    assert [item.proposed_value for item in report.candidates] == ["blocked"]
    assert report.inactive_or_superseded == 1


def test_empty_context_metadata_does_not_match_specific_query():
    base = TemporalKnowledgeBase([temporal("a", "clear")])
    report = reason_over_temporal_evidence(
        base, subject="road", relation="condition", as_of=NOW,
        context_tags=("rain",),
    )
    assert report.candidates == ()
    assert report.context_mismatches == 1
    assert report.requires_review is True


def test_invalid_duplicate_context_metadata_is_rejected():
    base = TemporalKnowledgeBase([temporal("a", "clear")])
    with pytest.raises(ValueError, match="duplicate"):
        reason_over_temporal_evidence(
            base, subject="road", relation="condition", as_of=NOW,
            evidence_contexts=(ContextualEvidence("a"), ContextualEvidence("a")),
        )
