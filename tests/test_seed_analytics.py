import pytest

from nexus_core.experiment_registry import ExperimentRunRecord
from nexus_core.seed_analytics import summarize_seed_stability


def _record(
    run_id, seed, value, *, metric="candidate_validation_mse", config=None,
    fingerprint="a" * 64, split=None,
):
    return ExperimentRunRecord(
        run_id=run_id,
        created_at="2026-12-13T12:00:00+00:00",
        dataset_fingerprint=fingerprint,
        seed=seed,
        config=tuple(sorted((config or {"epochs": 5, "learning_rate": 0.001, "seed": seed}).items())),
        example_counts=(("test", 6), ("training", 40), ("validation", 8)),
        episode_ids=split or (
            ("test", ("e3",)),
            ("training", ("e1",)),
            ("validation", ("e2",)),
        ),
        metrics=((metric, value),),
        eligible_for_staging=False,
        excluded_unverified=0,
    )


def test_seed_analytics_reports_descriptive_distribution():
    report = summarize_seed_stability((
        _record("run-a", 11, 0.2),
        _record("run-b", 22, 0.4),
        _record("run-c", 33, 0.3),
    ))

    assert report.metric == "candidate_validation_mse"
    assert report.run_count == 3
    assert report.seeds == (11, 22, 33)
    assert report.mean == pytest.approx(0.3)
    assert report.median == pytest.approx(0.3)
    assert report.population_stddev == pytest.approx(0.0816496581)
    assert report.minimum == pytest.approx(0.2)
    assert report.maximum == pytest.approx(0.4)
    assert report.value_range == pytest.approx(0.2)


def test_seed_analytics_allows_metric_selection():
    records = (
        _record("run-a", 11, 0.7, metric="candidate_test_mse"),
        _record("run-b", 22, 0.5, metric="candidate_test_mse"),
    )
    report = summarize_seed_stability(records, metric="candidate_test_mse")
    assert report.mean == pytest.approx(0.6)


def test_seed_analytics_rejects_mismatched_dataset_splits_or_configs():
    first = _record("run-a", 11, 0.2)
    with pytest.raises(ValueError, match="dataset fingerprint"):
        summarize_seed_stability((first, _record("run-b", 22, 0.3, fingerprint="b" * 64)))
    other_split = (("test", ("e6",)), ("training", ("e4",)), ("validation", ("e5",)))
    with pytest.raises(ValueError, match="identical"):
        summarize_seed_stability((first, _record("run-b", 22, 0.3, split=other_split)))
    with pytest.raises(ValueError, match="apart from seed"):
        summarize_seed_stability((
            first,
            _record("run-b", 22, 0.3, config={"epochs": 9, "learning_rate": 0.001, "seed": 22}),
        ))


def test_seed_analytics_rejects_duplicate_seeds_run_ids_and_missing_metrics():
    first = _record("run-a", 11, 0.2)
    with pytest.raises(ValueError, match="unique random seed"):
        summarize_seed_stability((first, _record("run-b", 11, 0.3)))
    with pytest.raises(ValueError, match="unique run IDs"):
        summarize_seed_stability((first, _record("run-a", 22, 0.3)))
    with pytest.raises(ValueError, match="missing metric"):
        summarize_seed_stability(
            (_record("run-a", 11, 0.2), _record("run-b", 22, 0.3)),
            metric="unknown",
        )


def test_seed_analytics_requires_at_least_two_runs():
    with pytest.raises(ValueError, match="at least two"):
        summarize_seed_stability((_record("run-a", 11, 0.2),))
