import pytest
import torch

from nexus_core.adaptation_pipeline import build_candidate
from nexus_core.experience import Experience
from nexus_core.model import UELTransitionModel


def _records(prefix: str, count: int) -> list[Experience]:
    records = []
    for index in range(count):
        state = (30.0 + index, 50.0, 40.0)
        observed = (state[0] + 2.0, 50.0, 40.0)
        records.append(
            Experience(
                previous_state=state,
                action="WAIT",
                predicted_state=state,
                observed_state=observed,
                source="controlled-test",
                verified=True,
                episode_id=f"{prefix}-{index}",
            )
        )
    return records


def test_candidate_training_does_not_mutate_baseline_parameters():
    torch.manual_seed(12)
    baseline = UELTransitionModel(hidden_dim=16)
    before = [parameter.detach().clone() for parameter in baseline.parameters()]

    result = build_candidate(
        baseline,
        _records("train", 12),
        _records("validation", 20),
        epochs=2,
        batch_size=4,
        seed=3,
    )

    assert all(torch.equal(old, new) for old, new in zip(before, baseline.parameters()))
    assert result.candidate_model is not baseline
    assert result.validation_examples == 20
    assert len(result.training_loss_history) == 2


def test_candidate_pipeline_requires_verified_experiences():
    unverified = _records("train", 3)
    unverified[0] = Experience(
        previous_state=(30, 50, 40),
        action="WAIT",
        predicted_state=(30, 50, 40),
        observed_state=(32, 50, 40),
        verified=False,
        episode_id="unverified",
    )
    with pytest.raises(ValueError, match="verified"):
        build_candidate(
            UELTransitionModel(hidden_dim=16),
            unverified,
            _records("validation", 20),
            epochs=1,
        )


def test_candidate_pipeline_rejects_episode_leakage():
    training = _records("shared", 3)
    validation = _records("validation", 20)
    validation[0] = Experience(
        previous_state=(30, 50, 40),
        action="WAIT",
        predicted_state=(30, 50, 40),
        observed_state=(32, 50, 40),
        episode_id="shared-0",
    )
    with pytest.raises(ValueError, match="disjoint"):
        build_candidate(
            UELTransitionModel(hidden_dim=16),
            training,
            validation,
            epochs=1,
        )


def test_validation_gate_does_not_automatically_promote_candidate():
    result = build_candidate(
        UELTransitionModel(hidden_dim=16),
        _records("train", 12),
        _records("validation", 20),
        epochs=1,
        min_relative_improvement=0.99,
    )
    assert not result.decision.eligible_for_staging
    # The pipeline returns a candidate for review; it has no production-model
    # reference and exposes no automatic promotion operation.
    assert result.candidate_model is not None
