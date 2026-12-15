import pytest

torch = pytest.importorskip("torch")

from nexus_core.unified_uel_benchmark import run_unified_uel_benchmark


def test_unified_benchmark_composes_three_synthetic_families():
    report = run_unified_uel_benchmark(
        seeds=(3,),
        train_episodes=12,
        validation_episodes=6,
        test_episodes=6,
        epochs=1,
        batch_size=16,
        hidden_dim=12,
        data_seed=71,
    )
    assert report.family_names == (
        "delayed_order", "variable_token", "ordered_history"
    )
    assert len(report.sequence_families.family_results) == 2
    assert report.ordered_history.seed_count == 1
    assert report.total_model_runs == 3
    assert report.ordered_history.results[0].mean_memory_validation_mse >= 0
    assert report.ordered_history.results[0].recurrent_validation_mse >= 0
    assert report.ordered_history.results[0].mean_memory_order_probe_mse >= 0
    assert report.ordered_history.results[0].recurrent_order_probe_mse >= 0


def test_unified_benchmark_rejects_invalid_seeds():
    with pytest.raises(ValueError, match="at least one"):
        run_unified_uel_benchmark(seeds=(), epochs=1)
    with pytest.raises(ValueError, match="unique"):
        run_unified_uel_benchmark(seeds=(2, 2), epochs=1)
    with pytest.raises(ValueError, match="integers"):
        run_unified_uel_benchmark(seeds=(2, True), epochs=1)
