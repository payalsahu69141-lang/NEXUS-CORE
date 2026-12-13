import pytest

from nexus_core.error_analysis import analyze_prediction_errors
from nexus_core.experience import Experience


def record(action, predicted, observed, *, verified=True):
    return Experience(
        previous_state=(40, 50, 10),
        action=action,
        predicted_state=predicted,
        observed_state=observed,
        verified=verified,
    )


def test_reports_overall_action_and_dimension_errors():
    report = analyze_prediction_errors([
        record("WATER", (10, 20, 30), (12, 18, 30)),
        record("WAIT", (10, 20, 30), (10, 24, 27)),
    ])
    assert report.overall.count == 6
    assert report.overall.mean_absolute_error == pytest.approx(11 / 6)
    assert report.overall.mean_signed_error == pytest.approx(1 / 6)
    assert report.by_action["WATER"].count == 3
    assert report.by_action["WATER"].mean_absolute_error == pytest.approx(4 / 3)
    assert report.by_dimension["state_1"].mean_absolute_error == pytest.approx(3.0)


def test_unverified_records_are_excluded_by_default():
    report = analyze_prediction_errors([
        record("WAIT", (10, 20, 30), (11, 20, 30)),
        record("WATER", (10, 20, 30), (99, 99, 99), verified=False),
    ])
    assert report.overall.count == 3
    assert report.excluded_unverified == 1
    assert set(report.by_action) == {"WAIT"}


def test_can_include_unverified_records_explicitly():
    report = analyze_prediction_errors([
        record("WAIT", (10, 20, 30), (11, 20, 30)),
        record("WAIT", (10, 20, 30), (12, 20, 30), verified=False),
    ], verified_only=False)
    assert report.overall.count == 6
    assert report.excluded_unverified == 0


def test_rejects_empty_or_all_unverified_inputs():
    with pytest.raises(ValueError, match="at least one"):
        analyze_prediction_errors([])
    with pytest.raises(ValueError, match="no eligible"):
        analyze_prediction_errors([
            record("WAIT", (10, 20, 30), (11, 20, 30), verified=False)
        ])
