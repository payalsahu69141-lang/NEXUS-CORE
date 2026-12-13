import math
import pytest

from nexus_core.causal import InterventionRecord, estimate_paired_effect


def test_estimator_uses_matched_verified_interventions():
    records = []
    for start in (20.0, 40.0, 60.0):
        records.append(InterventionRecord((start,), "WATER", (start + 10,), verified=True))
        records.append(InterventionRecord((start,), "WAIT", (start + 2,), verified=True))
    records.append(InterventionRecord((20.0,), "WATER", (99.0,), verified=False))
    result = estimate_paired_effect(
        records, treatment_action="WATER", control_action="WAIT"
    )
    assert result.matched_pairs == 3
    assert result.mean_effect == pytest.approx((8.0,))
    assert result.sample_stddev == pytest.approx((0.0,))
    assert result.standard_error == pytest.approx((0.0,))
    assert result.mean_match_distance == 0.0
    assert "not prove" in result.interpretation


def test_unmatched_or_insufficient_pairs_are_rejected():
    records = [
        InterventionRecord((10.0,), "WATER", (20.0,)),
        InterventionRecord((90.0,), "WAIT", (10.0,)),
    ]
    with pytest.raises(ValueError, match="insufficient matched"):
        estimate_paired_effect(records, treatment_action="WATER", control_action="WAIT")


def test_intervention_records_reject_non_finite_context_and_state():
    with pytest.raises(ValueError, match="context values must be finite"):
        InterventionRecord((10.0,), "WAIT", (20.0,), context=(math.nan,))
    with pytest.raises(ValueError, match="state and outcome values must be finite"):
        InterventionRecord((math.inf,), "WAIT", (20.0,))


def test_estimator_rejects_non_finite_tolerance_and_dimension_mismatch():
    records = [
        InterventionRecord((10.0,), "WATER", (20.0,)),
        InterventionRecord((10.0,), "WAIT", (10.0,)),
    ]
    with pytest.raises(ValueError, match="finite"):
        estimate_paired_effect(
            records, treatment_action="WATER", control_action="WAIT",
            state_tolerance=math.inf,
        )
    inconsistent = records + [
        InterventionRecord((10.0, 20.0), "WATER", (20.0,)),
    ]
    with pytest.raises(ValueError, match="consistent dimensions"):
        estimate_paired_effect(
            inconsistent, treatment_action="WATER", control_action="WAIT",
        )


def test_matching_uses_closest_pairs_and_reports_variability():
    records = [
        InterventionRecord((0.0,), "WATER", (20.0,)),
        InterventionRecord((0.9,), "WATER", (30.0,)),
        InterventionRecord((0.5,), "WAIT", (10.0,)),
        InterventionRecord((0.0,), "WAIT", (10.0,)),
    ]
    result = estimate_paired_effect(
        records, treatment_action="WATER", control_action="WAIT",
        state_tolerance=1.0, min_pairs=2,
    )
    assert result.matched_pairs == 2
    assert result.mean_effect == pytest.approx((15.0,))
    assert result.sample_stddev == pytest.approx((7.0710678,))
    assert result.standard_error == pytest.approx((5.0,))
