import pytest
import torch

from nexus_core.adaptive_evaluation import compare_adaptive_training
from nexus_core.experience import Experience
from nexus_core.model import UELTransitionModel


ACTIONS = ("WATER", "WAIT", "MORE_LIGHT", "LESS_LIGHT")


def _records(prefix: str, count_per_action: int = 5) -> list[Experience]:
    records = []
    for action_index, action in enumerate(ACTIONS):
        for index in range(count_per_action):
            base = 25.0 + index * 4 + action_index
            state = (base, 45.0 + action_index, 55.0 - index)
            observed = (min(base + 2.0, 99), 46.0 + action_index, 54.0 - index)
            records.append(Experience(
                previous_state=state, action=action,
                predicted_state=state, observed_state=observed,
                source="controlled-evaluation", verified=True,
                episode_id=f"{prefix}-{action}-{index}",
            ))
    return records


def test_paired_comparison_reports_both_methods_without_promoting():
    torch.manual_seed(22)
    baseline = UELTransitionModel(hidden_dim=16)
    before = [p.detach().clone() for p in baseline.parameters()]
    report = compare_adaptive_training(
        baseline, _records("train"), _records("validation"), _records("test"),
        seeds=(3, 7), epochs=1, batch_size=8,
        min_verified_examples=1, min_relative_improvement=0.0,
        min_test_examples=20, min_examples_per_action=3,
    )
    assert len(report.runs) == 2
    assert report.mean_uniform_test_mse >= 0
    assert report.mean_adaptive_test_mse >= 0
    assert report.mean_test_mse_difference == pytest.approx(
        report.mean_adaptive_test_mse - report.mean_uniform_test_mse
    )
    assert all(run.uniform_test_mse >= 0 and run.adaptive_test_mse >= 0 for run in report.runs)
    assert all(torch.equal(old, new) for old, new in zip(before, baseline.parameters()))


def test_comparison_rejects_split_leakage_and_duplicate_seeds():
    baseline = UELTransitionModel(hidden_dim=16)
    train = _records("train")
    validation = _records("validation")
    test = _records("test")
    with pytest.raises(ValueError, match="disjoint"):
        compare_adaptive_training(
            baseline, train, validation, train, seeds=(1,), epochs=1
        )
    with pytest.raises(ValueError, match="unique"):
        compare_adaptive_training(
            baseline, train, validation, test, seeds=(1, 1), epochs=1
        )


def test_comparison_requires_nonempty_seeds():
    with pytest.raises(ValueError, match="seed"):
        compare_adaptive_training(
            UELTransitionModel(hidden_dim=16),
            _records("train"), _records("validation"), _records("test"),
            seeds=(), epochs=1,
        )
