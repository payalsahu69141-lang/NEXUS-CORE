import json

import pytest

from nexus_core.experiment_registry import (
    ExperimentRunRecord,
    JsonlExperimentRegistry,
)


def _record(run_id="run-001"):
    return ExperimentRunRecord(
        run_id=run_id,
        created_at="2026-12-13T12:00:00+00:00",
        dataset_fingerprint="a" * 64,
        seed=17,
        config=(("batch_size", 8), ("device", "cpu"), ("epochs", 2)),
        example_counts=(("test", 6), ("training", 40), ("validation", 8)),
        episode_ids=(("test", ("e3",)), ("training", ("e1",)), ("validation", ("e2",))),
        metrics=(("baseline_test_mse", 0.2), ("candidate_test_mse", 0.1)),
        eligible_for_staging=True,
        excluded_unverified=1,
    )


def test_record_round_trips_as_json():
    original = _record()
    restored = ExperimentRunRecord.from_dict(json.loads(json.dumps(original.to_dict())))
    assert restored == original


def test_registry_appends_and_reads_records_in_order(tmp_path):
    registry = JsonlExperimentRegistry(tmp_path / "runs" / "experiments.jsonl")
    first, second = _record("run-001"), _record("run-002")
    assert registry.read_all() == ()
    registry.append(first)
    registry.append(second)
    assert registry.read_all() == (first, second)
    assert len(registry.path.read_text(encoding="utf-8").splitlines()) == 2


def test_registry_rejects_duplicate_run_ids(tmp_path):
    registry = JsonlExperimentRegistry(tmp_path / "experiments.jsonl")
    registry.append(_record())
    with pytest.raises(ValueError, match="already exists"):
        registry.append(_record())


def test_registry_fails_loudly_on_corrupt_line(tmp_path):
    path = tmp_path / "experiments.jsonl"
    path.write_text('{"broken": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        JsonlExperimentRegistry(path).read_all()


def test_record_rejects_invalid_fingerprint_and_non_finite_metric():
    with pytest.raises(ValueError, match="SHA-256"):
        _record().__class__(
            run_id="bad", created_at="2026-12-13T12:00:00+00:00",
            dataset_fingerprint="not-a-hash", seed=1, config=(),
            example_counts=(), episode_ids=(), metrics=(),
            eligible_for_staging=False, excluded_unverified=0,
        )
    with pytest.raises(ValueError, match="finite"):
        _record().__class__(
            run_id="bad-metric", created_at="2026-12-13T12:00:00+00:00",
            dataset_fingerprint="a" * 64, seed=1, config=(),
            example_counts=(), episode_ids=(), metrics=(("mse", float("nan")),),
            eligible_for_staging=False, excluded_unverified=0,
        )
