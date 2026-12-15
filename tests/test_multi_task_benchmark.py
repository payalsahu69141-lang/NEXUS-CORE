import math

import pytest

from nexus_core.multi_task_benchmark import run_multi_task_benchmark


def test_multi_task_benchmark_reports_both_families_and_paired_runs():
    report = run_multi_task_benchmark(
        seeds=(3, 5),
        train_episodes=12,
        validation_episodes=6,
        test_episodes=6,
        epochs=1,
        batch_size=16,
        hidden_dim=16,
        data_seed=71,
    )
    assert tuple(item.family for item in report.family_results) == (
        "delayed_order", "variable_token"
    )
    assert report.total_runs == 4
    assert all(item.run_count == 2 for item in report.family_results)
    assert all(item.recurrent_wins in (0, 1, 2) for item in report.family_results)
    assert all(item.recurrent_validation_wins in (0, 1, 2) for item in report.family_results)
    assert math.isfinite(report.aggregate_mean_test_mse_difference)
    assert math.isfinite(report.aggregate_mean_validation_mse_difference)
    assert 0 <= report.aggregate_recurrent_win_rate <= 1
    assert 0 <= report.aggregate_recurrent_validation_win_rate <= 1
    for family in report.family_results:
        assert family.mean_memory_validation_mse >= 0
        assert family.recurrent_validation_mse >= 0


def test_multi_task_benchmark_rejects_duplicate_or_empty_seeds():
    with pytest.raises(ValueError):
        run_multi_task_benchmark(seeds=())
    with pytest.raises(ValueError):
        run_multi_task_benchmark(seeds=(4, 4))


def test_multi_task_benchmark_rejects_invalid_learning_rate():
    with pytest.raises(ValueError):
        run_multi_task_benchmark(seeds=(1,), learning_rate=float("nan"))
