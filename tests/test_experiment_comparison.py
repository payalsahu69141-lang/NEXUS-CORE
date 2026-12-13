import pytest

from nexus_core.experiment_comparison import compare_experiment_runs
from nexus_core.experiment_registry import ExperimentRunRecord


def _record(run_id, validation, test=0.3, *, fingerprint="a" * 64, split=None):
    episode_ids = split or (
        ("test", ("e3",)),
        ("training", ("e1",)),
        ("validation", ("e2",)),
    )
    return ExperimentRunRecord(
        run_id=run_id,
        created_at="2026-12-13T12:00:00+00:00",
        dataset_fingerprint=fingerprint,
        seed=17,
        config=(("epochs", 2),),
        example_counts=(("test", 6), ("training", 40), ("validation", 8)),
        episode_ids=episode_ids,
        metrics=(
            ("baseline_test_mse", 0.4),
            ("candidate_test_mse", test),
            ("candidate_validation_mse", validation),
        ),
        eligible_for_staging=False,
        excluded_unverified=0,
    )


def test_comparison_orders_runs_and_reports_metric_deltas_without_selection():
    report = compare_experiment_runs((
        _record("run-b", 0.25),
        _record("run-a", 0.10),
        _record("run-c", 0.10),
    ))

    assert report.metric == "candidate_validation_mse"
    assert report.run_count == 3
    assert report.best_metric_value == 0.10
    assert report.best_run_ids == ("run-a", "run-c")
    assert [(row.run_id, row.rank, row.delta_from_best) for row in report.comparisons] == [
        ("run-a", 1, 0.0),
        ("run-c", 1, 0.0),
        ("run-b", 3, pytest.approx(0.15)),
    ]


def test_comparison_supports_higher_is_better_metrics():
    report = compare_experiment_runs(
        (_record("run-a", 0.2, test=0.4), _record("run-b", 0.3, test=0.8)),
        metric="candidate_test_mse",
        lower_is_better=False,
    )
    assert report.best_run_ids == ("run-b",)
    assert report.best_metric_value == 0.8
    assert report.comparisons[1].delta_from_best == pytest.approx(0.4)


def test_comparison_rejects_different_dataset_fingerprints():
    with pytest.raises(ValueError, match="same dataset fingerprint"):
        compare_experiment_runs((
            _record("run-a", 0.1),
            _record("run-b", 0.2, fingerprint="b" * 64),
        ))


def test_comparison_rejects_different_episode_splits():
    other_split = (
        ("test", ("e6",)),
        ("training", ("e4",)),
        ("validation", ("e5",)),
    )
    with pytest.raises(ValueError, match="identical"):
        compare_experiment_runs((
            _record("run-a", 0.1),
            _record("run-b", 0.2, split=other_split),
        ))


def test_comparison_rejects_missing_metric_and_duplicate_run_ids():
    first = _record("run-a", 0.1)
    second = _record("run-b", 0.2)
    with pytest.raises(ValueError, match="missing metric"):
        compare_experiment_runs((first, second), metric="unknown_metric")
    with pytest.raises(ValueError, match="unique run IDs"):
        compare_experiment_runs((first, _record("run-a", 0.3)))


def test_comparison_requires_at_least_two_records():
    with pytest.raises(ValueError, match="at least two"):
        compare_experiment_runs((_record("run-a", 0.1),))
