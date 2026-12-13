import pytest

from nexus_core.contradiction import analyze_conflicts
from nexus_core.knowledge import Claim


def claim(obj, source, confidence, verified=False, subject="water", relation="state"):
    return Claim(subject, relation, obj, source, confidence, verified)


def test_verified_vs_unverified_is_flagged_without_selecting_winner():
    report = analyze_conflicts([
        claim("wet", "sensor-A", 0.8, True),
        claim("dry", "sensor-B", 0.9, False),
    ])
    case = report.cases[0]
    assert case.category == "verification_disagreement"
    assert case.distinct_sources == 2
    assert len(case.claims) == 2
    assert "Check verification" in case.recommended_review


def test_competing_verified_claims_are_not_ranked_as_truth():
    report = analyze_conflicts([
        claim("wet", "A", 0.9, True),
        claim("dry", "B", 0.7, True),
    ])
    assert report.cases[0].category == "competing_verified_claims"
    assert report.cases[0].confidence_spread == pytest.approx(0.2)


def test_unverified_confidence_gap_is_only_a_review_signal():
    report = analyze_conflicts([
        claim("wet", "A", 0.95),
        claim("dry", "B", 0.2),
    ], confidence_gap=0.5)
    assert report.cases[0].category == "confidence_disagreement"


def test_same_object_or_different_subject_is_not_a_conflict():
    report = analyze_conflicts([
        claim("wet", "A", 0.8),
        claim("wet", "B", 0.7),
        claim("dry", "C", 0.8, subject="air"),
    ])
    assert report.cases == ()


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        analyze_conflicts([], confidence_gap=1.5)
    with pytest.raises(TypeError):
        analyze_conflicts(["not-a-claim"])
