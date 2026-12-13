import math
import pytest

torch = pytest.importorskip("torch")

from nexus_core.sequence_generalization_task import generate_sequence_generalization_data
from nexus_core.sequence_generalization_experiment import run_sequence_generalization_experiment


def test_generalization_data_holds_out_longer_delay_and_keeps_splits_disjoint():
    data = generate_sequence_generalization_data(
        train_episodes=12, validation_episodes=4, test_episodes=6, seed=8
    )
    train_ids = {x.episode_id for x in data.train}
    validation_ids = {x.episode_id for x in data.validation}
    test_ids = {x.episode_id for x in data.test}
    assert not train_ids & validation_ids
    assert not train_ids & test_ids
    assert not validation_ids & test_ids
    assert data.train_max_steps <= 4
    assert data.validation_max_steps <= 4
    assert data.test_max_steps == 6


def test_test_episodes_have_same_event_set_but_order_dependent_targets():
    data = generate_sequence_generalization_data(
        train_episodes=8, validation_episodes=4, test_episodes=2, seed=11
    )
    episodes = {}
    for item in data.test:
        episodes.setdefault(item.episode_id, []).append(item)
    values = list(episodes.values())
    assert len(values) == 2
    event_orders = [tuple(row.observed_state[0] for row in rows[:1]) for rows in values]
    assert {order[0] for order in event_orders} == {20.0, 80.0}
    targets = {rows[-1].observed_state[2] for rows in values}
    assert targets == {20.0, 80.0}


def test_generalization_experiment_reports_final_step_metrics():
    data = generate_sequence_generalization_data(
        train_episodes=16, validation_episodes=4, test_episodes=4, seed=19
    )
    report = run_sequence_generalization_experiment(
        data, epochs=2, batch_size=16, hidden_dim=16, seed=5
    )
    assert report.validation_episodes == 4
    assert report.test_episodes == 4
    assert report.train_max_steps <= 4
    assert report.test_max_steps == 6
    assert all(math.isfinite(value) and value >= 0 for value in (
        report.mean_memory_validation_final_mse,
        report.recurrent_validation_final_mse,
        report.mean_memory_test_final_mse,
        report.recurrent_test_final_mse,
    ))


def test_generalization_experiment_rejects_test_sequences_not_longer():
    data = generate_sequence_generalization_data(
        train_episodes=8, validation_episodes=4, test_episodes=4
    )
    from dataclasses import replace
    damaged = replace(data, test_max_steps=data.train_max_steps)
    with pytest.raises(ValueError, match="longer"):
        run_sequence_generalization_experiment(damaged, epochs=1)
