import pytest

pytest.importorskip("torch")

from nexus_core.retention_multiseed import evaluate_retention_multiple_seeds


def test_multiseed_retention_reports_each_seed_and_aggregates():
    report = evaluate_retention_multiple_seeds(
        seeds=(3, 7),
        train_episodes=4,
        test_episodes=2,
        steps_per_episode=2,
        epochs_per_task=1,
        batch_size=8,
        hidden_dim=8,
        data_seed=100,
    )
    assert report.seed_count == 2
    assert tuple(item.seed for item in report.runs) == (3, 7)
    assert report.std_sequential_forgetting >= 0
    assert report.std_replay_forgetting >= 0
    assert report.std_replay_retention_gain >= 0
    assert all(item.report.task_a_test_examples == 4 for item in report.runs)


def test_multiseed_retention_rejects_empty_or_duplicate_seeds():
    with pytest.raises(ValueError, match="at least one"):
        evaluate_retention_multiple_seeds(seeds=())
    with pytest.raises(ValueError, match="unique"):
        evaluate_retention_multiple_seeds(seeds=(5, 5))
