import math
import pytest

torch = pytest.importorskip("torch")

from nexus_core.sequence_generalization_task import generate_sequence_generalization_data
from nexus_core.sequence_generalization_multiseed import (
    evaluate_sequence_generalization_multiple_seeds,
)


def test_multiseed_reports_paired_delayed_sequence_results():
    data = generate_sequence_generalization_data(
        train_episodes=12, validation_episodes=4, test_episodes=4, seed=101
    )
    report = evaluate_sequence_generalization_multiple_seeds(
        data, (2, 5), epochs=1, batch_size=16, hidden_dim=12
    )
    assert report.seed_count == 2
    assert [row.seed for row in report.results] == [2, 5]
    assert 0 <= report.recurrent_test_wins <= 2
    assert report.test_mse_difference_population_stddev >= 0
    assert math.isfinite(report.mean_test_mse_difference)
    assert all(row.mean_memory_test_final_mse >= 0 for row in report.results)
    assert all(row.recurrent_test_final_mse >= 0 for row in report.results)


def test_multiseed_requires_nonempty_unique_integer_seeds():
    data = generate_sequence_generalization_data(
        train_episodes=6, validation_episodes=2, test_episodes=2
    )
    with pytest.raises(ValueError, match="at least one"):
        evaluate_sequence_generalization_multiple_seeds(data, (), epochs=1)
    with pytest.raises(ValueError, match="unique"):
        evaluate_sequence_generalization_multiple_seeds(data, (3, 3), epochs=1)
    with pytest.raises(ValueError, match="integers"):
        evaluate_sequence_generalization_multiple_seeds(data, (3, True), epochs=1)
