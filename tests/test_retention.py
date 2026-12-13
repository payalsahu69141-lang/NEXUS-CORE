import pytest

from nexus_core.retention import run_retention_experiment
from nexus_core.sequential_task import generate_sequential_task_data


def test_retention_experiment_reports_sequential_and_replay_metrics():
    data = generate_sequential_task_data(
        train_episodes=12, test_episodes=4, steps_per_episode=3, seed=31
    )
    report = run_retention_experiment(
        data, seed=31, epochs_per_task=2, batch_size=16, hidden_dim=16
    )
    assert report.task_a_train_examples == 36
    assert report.task_b_train_examples == 36
    assert report.task_a_test_examples == 12
    assert report.task_b_test_examples == 12
    assert report.task_a_mse_after_a >= 0
    assert report.task_a_mse_after_b >= 0
    assert report.task_b_mse_after_b >= 0
    assert report.task_a_mse_after_b_with_replay >= 0
    assert report.task_b_mse_after_b_with_replay >= 0


def test_retention_rejects_episode_leakage():
    from dataclasses import replace
    data = generate_sequential_task_data(
        train_episodes=2, test_episodes=2, steps_per_episode=2
    )
    leaked = (replace(data.task_a_test[0],
                      episode_id=data.task_a_train[0].episode_id),) + data.task_a_test[1:]
    altered = type(data)(
        data.task_a_train, leaked, data.task_b_train, data.task_b_test
    )
    with pytest.raises(ValueError, match="disjoint"):
        run_retention_experiment(altered, epochs_per_task=1)
