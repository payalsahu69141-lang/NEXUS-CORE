import pytest
import torch

from nexus_core.experience import Experience
from nexus_core.model import UELTransitionModel
from nexus_core.multi_seed import evaluate_multiple_seeds


def _records(prefix: str, count_per_action: int = 5) -> list[Experience]:
    records = []
    for action in ("WATER", "WAIT", "MORE_LIGHT", "LESS_LIGHT"):
        for index in range(count_per_action):
            state = (30.0 + index, 50.0, 40.0)
            records.append(Experience(
                previous_state=state,
                action=action,
                predicted_state=state,
                observed_state=(state[0] + 1.0, state[1], state[2]),
                source="multi-seed-test",
                verified=True,
                episode_id=f"{prefix}-{action}-{index}",
            ))
    return records


def _run(**overrides):
    torch.manual_seed(22)
    baseline = UELTransitionModel(hidden_dim=16)
    args = dict(
        baseline_model=baseline,
        training_experiences=_records("train", 5),
        validation_experiences=_records("validation", 5),
        test_experiences=_records("test", 5),
        seeds=(1, 2),
        epochs=1,
        batch_size=8,
        min_relative_improvement=2.0,
    )
    args.update(overrides)
    return baseline, evaluate_multiple_seeds(**args)


def test_multi_seed_runner_reports_each_seed_without_promoting():
    baseline, report = _run()
    assert [run.seed for run in report.runs] == [1, 2]
    assert report.eligible_runs == 0
    assert report.robustness_passes == 0
    assert report.robustness_pass_rate == 0.0
    assert report.mean_candidate_test_mse is None
    assert all(run.robustness is None for run in report.runs)
    assert all(run.validation_mse >= 0 for run in report.runs)
    assert all(parameter.grad is None for parameter in baseline.parameters())


def test_multi_seed_runner_rejects_duplicate_seeds():
    baseline = UELTransitionModel(hidden_dim=16)
    with pytest.raises(ValueError, match="unique"):
        evaluate_multiple_seeds(
            baseline, _records("train"), _records("validation"),
            _records("test"), (4, 4),
        )


def test_multi_seed_runner_rejects_test_episode_leakage():
    training = _records("train")
    test = _records("test")
    test[0] = Experience(
        previous_state=(30, 50, 40), action="WATER",
        predicted_state=(30, 50, 40), observed_state=(31, 50, 40),
        episode_id=training[0].episode_id,
    )
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_multiple_seeds(
            UELTransitionModel(hidden_dim=16), training,
            _records("validation"), test, (1,),
        )


def test_multi_seed_runner_requires_at_least_one_seed():
    with pytest.raises(ValueError, match="at least one"):
        evaluate_multiple_seeds(
            UELTransitionModel(hidden_dim=16), _records("train"),
            _records("validation"), _records("test"), (),
        )
