import pytest
from dataclasses import replace

from nexus_core.history_task import generate_history_task_data
from nexus_core.memory_generalization import run_memory_generalization


def test_memory_generalization_reports_disjoint_held_out_metrics():
    data = generate_history_task_data(
        train_episodes=24, validation_episodes=8, test_episodes=8,
        steps_per_episode=3, seed=21,
    )
    report = run_memory_generalization(
        data, seed=21, epochs=2, batch_size=16, hidden_dim=16
    )
    assert report.training_examples == 72
    assert report.validation_examples == 24
    assert report.test_examples == 24
    assert not report.training_episode_ids & report.validation_episode_ids
    assert not report.training_episode_ids & report.test_episode_ids
    assert not report.validation_episode_ids & report.test_episode_ids
    assert set(report.no_memory_test_mse_by_mode) == {"low", "high"}
    assert set(report.memory_test_mse_by_mode) == {"low", "high"}
    assert report.no_memory_test_mse >= 0
    assert report.memory_test_mse >= 0


def test_memory_generalization_rejects_episode_leakage():
    data = generate_history_task_data(
        train_episodes=2, validation_episodes=2, test_episodes=2,
        steps_per_episode=2,
    )
    validation = (replace(data.validation[0], episode_id=data.train[0].episode_id),) + data.validation[1:]
    altered = type(data)(data.train, validation, data.test)
    with pytest.raises(ValueError, match="disjoint"):
        run_memory_generalization(altered, epochs=1)


def test_memory_generalization_rejects_noncontiguous_episode_records():
    data = generate_history_task_data(
        train_episodes=2, validation_episodes=2, test_episodes=2,
        steps_per_episode=2,
    )
    broken = (data.train[0], data.train[2], data.train[1]) + data.train[3:]
    altered = type(data)(broken, data.validation, data.test)
    with pytest.raises(ValueError, match="contiguous"):
        run_memory_generalization(altered, epochs=1)
