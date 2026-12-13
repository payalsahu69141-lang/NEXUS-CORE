import pytest

from nexus_core.reasoning_verification import VerificationEvidence, verify_hypotheses


def ev(eid, source, observed, reviewed=True, hypothesis="h1"):
    return VerificationEvidence(
        hypothesis_id=hypothesis,
        expected_value="road clear",
        observed_value=observed,
        evidence_id=eid,
        source=source,
        independently_reviewed=reviewed,
    )


def test_unanimous_reviewed_evidence_supports_hypothesis():
    report = verify_hypotheses([ev("e1", "s1", "Road clear"), ev("e2", "s2", " road   clear ")])
    result = report.results[0]
    assert result.status == "supported"
    assert result.supporting_count == 2
    assert result.distinct_sources == 2


def test_unanimous_conflict_refutes_hypothesis_without_claiming_truth():
    report = verify_hypotheses([ev("e1", "s1", "blocked"), ev("e2", "s2", "blocked")])
    assert report.results[0].status == "refuted"
    assert report.results[0].conflicting_count == 2


def test_mixed_evidence_requires_review():
    report = verify_hypotheses([ev("e1", "s1", "road clear"), ev("e2", "s2", "blocked")])
    assert report.results[0].status == "conflicted"


def test_unreviewed_evidence_is_excluded_from_classification():
    report = verify_hypotheses([ev("e1", "s1", "road clear", reviewed=False)])
    result = report.results[0]
    assert result.status == "inconclusive"
    assert result.reviewed_count == 0
    assert result.excluded_unreviewed == 1
    assert report.excluded_unreviewed == 1


def test_single_source_does_not_meet_independence_coverage():
    report = verify_hypotheses([ev("e1", "s1", "road clear"), ev("e2", "s1", "road clear")])
    assert report.results[0].status == "inconclusive"
    assert report.results[0].distinct_sources == 1


def test_duplicate_evidence_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        verify_hypotheses([ev("same", "s1", "road clear"), ev("same", "s2", "road clear")])


@pytest.mark.parametrize("minimums", [(0, 1), (1, 0), (-1, 2)])
def test_invalid_thresholds_are_rejected(minimums):
    with pytest.raises(ValueError, match="positive"):
        verify_hypotheses([ev("e1", "s1", "road clear")],
                          min_reviewed_evidence=minimums[0],
                          min_distinct_sources=minimums[1])


def test_multiple_hypotheses_are_reported_separately():
    report = verify_hypotheses([
        ev("e1", "s1", "road clear", hypothesis="h1"),
        ev("e2", "s2", "road clear", hypothesis="h1"),
        ev("e3", "s3", "blocked", hypothesis="h2"),
        ev("e4", "s4", "blocked", hypothesis="h2"),
    ])
    assert [item.status for item in report.results] == ["supported", "refuted"]
