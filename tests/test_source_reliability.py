import pytest

from nexus_core.source_reliability import (
    SourceEvidence,
    assess_source_reliability,
)


def evidence(source, evidence_id, outcome, *, reviewed=True, reviewer="auditor"):
    return SourceEvidence(
        source=source, evidence_id=evidence_id, reviewer=reviewer,
        outcome=outcome, independently_reviewed=reviewed,
    )


def test_only_independently_reviewed_outcomes_affect_reliability():
    report = assess_source_reliability([
        evidence("feed-A", "e1", "supported"),
        evidence("feed-A", "e2", "refuted"),
        evidence("feed-A", "e3", "refuted", reviewed=False),
    ])
    source = report.sources[0]
    assert source.reviewed_count == 2
    assert source.supported_count == 1
    assert source.refuted_count == 1
    assert source.excluded_unreviewed == 1
    assert report.accepted_evidence == 2
    assert report.excluded_unreviewed == 1
    assert source.posterior_mean == pytest.approx(0.5)
    assert 0 <= source.wilson_lower_bound <= source.wilson_upper_bound <= 1


def test_small_sample_uncertainty_is_wide():
    report = assess_source_reliability([evidence("feed-A", "e1", "supported")])
    source = report.sources[0]
    assert source.wilson_lower_bound < 0.5
    assert source.wilson_upper_bound > 0.5


def test_unreviewed_only_source_is_reported_without_score_confidence():
    report = assess_source_reliability([
        evidence("feed-B", "e1", "supported", reviewed=False)
    ])
    source = report.sources[0]
    assert source.reviewed_count == 0
    assert source.posterior_mean == pytest.approx(0.5)
    assert source.wilson_lower_bound == 0.0
    assert source.wilson_upper_bound == 1.0


def test_duplicate_evidence_is_rejected():
    records = [
        evidence("feed-A", "same", "supported"),
        evidence("feed-B", "same", "supported"),
    ]
    with pytest.raises(ValueError, match="duplicate"):
        assess_source_reliability(records)


def test_source_cannot_review_its_own_evidence():
    with pytest.raises(ValueError, match="cannot independently review"):
        assess_source_reliability([
            evidence("feed-A", "e1", "supported", reviewer="feed-A")
        ])


def test_invalid_evidence_and_input_types_are_rejected():
    with pytest.raises(ValueError):
        SourceEvidence("feed", "e1", "auditor", "unknown", True)
    with pytest.raises(TypeError):
        assess_source_reliability(["not-evidence"])
