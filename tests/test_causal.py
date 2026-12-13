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
    assert "not proof of causality" in result.interpretation


def test_unmatched_or_insufficient_pairs_are_rejected():
    records = [
        InterventionRecord((10.0,), "WATER", (20.0,)),
        InterventionRecord((90.0,), "WAIT", (10.0,)),
    ]
    with pytest.raises(ValueError):
        estimate_paired_effect(records, treatment_action="WATER", control_action="WAIT")
