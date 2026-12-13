import pytest

torch = pytest.importorskip("torch")

from nexus_core.experiment import generate_experiment_data, run_experiment_001


def test_experiment_splits_are_deterministic_and_episode_disjoint():
    first = generate_experiment_data(
        train_episodes=3, validation_episodes=2, test_episodes=2,
        steps_per_episode=4, seed=123,
    )
    second = generate_experiment_data(
        train_episodes=3, validation_episodes=2, test_episodes=2,
        steps_per_episode=4, seed=123,
    )
    assert first == second
    train_ids = {item.episode_id for item in first.train}
    validation_ids = {item.episode_id for item in first.validation}
    test_ids = {item.episode_id for item in first.test}
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)


def test_experiment_runs_all_four_ablations_and_reports_finite_scores():
    data = generate_experiment_data(
        train_episodes=4, validation_episodes=2, test_episodes=2,
        steps_per_episode=5, seed=9,
    )
    report = run_experiment_001(seed=9, epochs=1, batch_size=8, data=data)
    assert set(report.models) == {
        "A_state_only", "B_state_memory", "C_state_event", "D_state_event_memory"
    }
    assert report.persistence_test_mse >= 0
    for score in report.models.values():
        assert score.validation_mse >= 0
        assert score.test_mse >= 0
        assert score.test_mse_by_action
