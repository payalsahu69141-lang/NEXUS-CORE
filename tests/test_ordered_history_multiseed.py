import pytest
torch = pytest.importorskip("torch")

from nexus_core.ordered_history_task import generate_ordered_history_data
from nexus_core.ordered_history_multiseed import evaluate_ordered_history_multiple_seeds


def test_multiseed_reports_paired_results_without_selection():
    data = generate_ordered_history_data(
        train_episodes=12, validation_episodes=4, test_episodes=4, seed=77
    )
    report = evaluate_ordered_history_multiple_seeds(
        data, (3, 7), epochs=1, batch_size=16, hidden_dim=12
    )
    assert report.seed_count == 2
    assert [item.seed for item in report.results] == [3, 7]
    assert 0 <= report.recurrent_test_wins <= 2
    assert 0 <= report.recurrent_order_probe_wins <= 2
    assert report.test_mse_difference_population_stddev >= 0
    assert all(item.mean_memory_test_mse >= 0 for item in report.results)
    assert all(item.recurrent_test_mse >= 0 for item in report.results)


def test_multiseed_requires_seeds():
    data = generate_ordered_history_data(
        train_episodes=4, validation_episodes=2, test_episodes=2
    )
    with pytest.raises(ValueError, match="at least one"):
        evaluate_ordered_history_multiple_seeds(data, (), epochs=1)


def test_multiseed_rejects_duplicate_or_non_integer_seeds():
    data = generate_ordered_history_data(
        train_episodes=4, validation_episodes=2, test_episodes=2
    )
    with pytest.raises(ValueError, match="unique"):
        evaluate_ordered_history_multiple_seeds(data, (2, 2), epochs=1)
    with pytest.raises(ValueError, match="integers"):
        evaluate_ordered_history_multiple_seeds(data, (2, True), epochs=1)
