import pytest

torch = pytest.importorskip("torch")

from nexus_core.cross_task_transfer import run_cross_task_transfer_experiment


def test_cross_task_transfer_runs_both_directions_with_validation_and_test():
    report = run_cross_task_transfer_experiment(
        seed=17, train_episodes=8, validation_episodes=4,
        test_episodes=4, epochs=1, batch_size=16, hidden_dim=12,
    )
    assert report.seed == 17
    assert [(x.source_family, x.target_family) for x in report.directions] == [
        ("delayed_order", "variable_token"),
        ("variable_token", "delayed_order"),
    ]
    for result in report.directions:
        assert result.target_only_validation_mse >= 0
        assert result.transferred_validation_mse >= 0
        assert result.target_only_test_mse >= 0
        assert result.transferred_test_mse >= 0


def test_cross_task_transfer_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="positive"):
        run_cross_task_transfer_experiment(train_episodes=0, epochs=1)
    with pytest.raises(ValueError, match="finite"):
        run_cross_task_transfer_experiment(learning_rate=float("nan"))
