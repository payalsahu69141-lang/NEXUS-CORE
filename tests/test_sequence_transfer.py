import math

import pytest

from nexus_core.sequence_transfer_task import generate_sequence_transfer_data
from nexus_core.sequence_transfer_experiment import run_sequence_transfer_experiment


def _episodes(records):
    grouped = {}
    for item in records:
        grouped.setdefault(item.episode_id, []).append(item)
    return grouped


def test_transfer_data_has_disjoint_splits_and_longer_test_sequences():
    data = generate_sequence_transfer_data(
        train_episodes=12, validation_episodes=6, test_episodes=6, seed=9
    )
    train_ids = {item.episode_id for item in data.train}
    validation_ids = {item.episode_id for item in data.validation}
    test_ids = {item.episode_id for item in data.test}
    assert not train_ids & validation_ids
    assert not train_ids & test_ids
    assert not validation_ids & test_ids
    assert data.test_max_steps == 6
    assert data.train_max_steps <= 4


def test_each_final_target_encodes_first_event_value():
    data = generate_sequence_transfer_data(
        train_episodes=10, validation_episodes=4, test_episodes=4, seed=19
    )
    for records in (data.train, data.validation, data.test):
        for episode in _episodes(records).values():
            first_event = episode[0].observed_state[0]
            second_event = next(
                item.observed_state[0] for item in episode[1:]
                if item.observed_state[0] != 50.0
            )
            assert first_event != second_event
            assert episode[-1].observed_state[2] == pytest.approx(first_event)
            assert episode[-1].observed_state[0] == 50.0


def test_transfer_experiment_reports_finite_final_step_metrics():
    data = generate_sequence_transfer_data(
        train_episodes=16, validation_episodes=6, test_episodes=6, seed=29
    )
    report = run_sequence_transfer_experiment(
        data, seed=31, epochs=2, batch_size=16, hidden_dim=16
    )
    mse_values = (
        report.mean_memory_validation_final_mse,
        report.recurrent_validation_final_mse,
        report.mean_memory_test_final_mse,
        report.recurrent_test_final_mse,
    )
    assert all(math.isfinite(value) and value >= 0 for value in mse_values)
    assert math.isfinite(report.test_mse_difference)
    assert report.validation_episodes == 6
    assert report.test_episodes == 6


def test_generator_rejects_invalid_episode_counts():
    with pytest.raises(ValueError):
        generate_sequence_transfer_data(train_episodes=0)
