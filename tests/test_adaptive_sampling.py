import pytest
import torch

from nexus_core.adaptive_sampling import (
    build_prioritized_candidate,
    compute_error_sampling_weights,
)
from nexus_core.experience import Experience
from nexus_core.model import UELTransitionModel
from nexus_core.training import compute_example_losses


def _records(prefix: str, count: int) -> list[Experience]:
    return [
        Experience(
            previous_state=(30.0 + index, 50.0, 40.0),
            action="WAIT",
            predicted_state=(30.0 + index, 50.0, 40.0),
            observed_state=(32.0 + index, 50.0, 40.0),
            verified=True,
            episode_id=f"{prefix}-{index}",
        )
        for index in range(count)
    ]


def test_weights_are_positive_bounded_and_follow_training_error_order():
    torch.manual_seed(4)
    model = UELTransitionModel(hidden_dim=16)
    records = _records("train", 8)
    weights = compute_error_sampling_weights(model, records)
    losses = compute_example_losses(model, records)

    assert len(weights) == len(records)
    assert all(weight > 0 for weight in weights)
    assert sum(weights) / len(weights) == pytest.approx(1.0)
    for left in range(len(records)):
        for right in range(len(records)):
            if losses[left] > losses[right] + 1e-10:
                assert weights[left] >= weights[right]


def test_weight_generation_rejects_unverified_records():
    records = _records("train", 2)
    records[0] = Experience(
        previous_state=(30, 50, 40), action="WAIT",
        predicted_state=(30, 50, 40), observed_state=(32, 50, 40),
        verified=False, episode_id="unverified",
    )
    with pytest.raises(ValueError, match="verified"):
        compute_error_sampling_weights(UELTransitionModel(hidden_dim=16), records)


def test_prioritized_candidate_keeps_baseline_unchanged_and_splits_separate():
    torch.manual_seed(9)
    baseline = UELTransitionModel(hidden_dim=16)
    before = [parameter.detach().clone() for parameter in baseline.parameters()]
    result = build_prioritized_candidate(
        baseline, _records("train", 16), _records("validation", 20),
        epochs=2, batch_size=4, seed=5,
    )
    assert all(torch.equal(old, new) for old, new in zip(before, baseline.parameters()))
    assert result.candidate_model is not baseline
    assert result.training_episode_ids.isdisjoint(result.validation_episode_ids)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0}, {"epsilon": 0}, {"min_weight": 0},
        {"min_weight": 2, "max_weight": 1},
    ],
)
def test_invalid_weight_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        compute_error_sampling_weights(
            UELTransitionModel(hidden_dim=16), _records("train", 3), **kwargs
        )
