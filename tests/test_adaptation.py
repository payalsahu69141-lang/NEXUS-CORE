import pytest

from nexus_core.adaptation import authorize_promotion, evaluate_candidate


def test_candidate_with_sufficient_verified_data_can_pass_staging_gate():
    decision = evaluate_candidate(
        baseline_validation_mse=0.10,
        candidate_validation_mse=0.08,
        verified_examples=100,
    )
    assert decision.eligible_for_staging
    assert decision.relative_improvement == pytest.approx(0.2)
    assert not authorize_promotion(decision, human_approved=False)
    assert authorize_promotion(decision, human_approved=True)


def test_candidate_is_rejected_when_verified_data_is_insufficient():
    decision = evaluate_candidate(
        baseline_validation_mse=0.10,
        candidate_validation_mse=0.01,
        verified_examples=5,
    )
    assert not decision.eligible_for_staging


def test_candidate_is_rejected_without_required_improvement():
    decision = evaluate_candidate(
        baseline_validation_mse=0.10,
        candidate_validation_mse=0.0995,
        verified_examples=100,
    )
    assert not decision.eligible_for_staging


def test_invalid_metrics_are_rejected():
    with pytest.raises(ValueError):
        evaluate_candidate(
            baseline_validation_mse=0.0,
            candidate_validation_mse=0.01,
            verified_examples=100,
        )
