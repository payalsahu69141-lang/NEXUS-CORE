import torch

from nexus_core.experience import Experience
from nexus_core.experiment_registry import JsonlExperimentRegistry
from nexus_core.model import UELTransitionModel
from nexus_core.training_orchestrator import (
    TrainingRunConfig,
    run_training_orchestration,
)


def _episodes(count=30):
    rows = []
    for episode in range(count):
        for step in range(2):
            base = 25.0 + episode + step
            rows.append(Experience(
                previous_state=(base, 45.0, 35.0),
                action="WAIT",
                predicted_state=(base, 45.0, 35.0),
                observed_state=(base + 1.5, 45.0, 35.0),
                episode_id=f"episode-{episode}",
                source="orchestrator-test",
            ))
    return rows


def test_orchestrator_runs_all_stages_and_keeps_episode_splits_disjoint():
    torch.manual_seed(4)
    baseline = UELTransitionModel(hidden_dim=16)
    before = [p.detach().clone() for p in baseline.parameters()]
    report = run_training_orchestration(
        baseline,
        _episodes(),
        config=TrainingRunConfig(
            seed=9, epochs=2, batch_size=8, min_verified_examples=1
        ),
    )
    assert report.training_examples > 0
    assert report.validation_examples > 0
    assert report.test_examples > 0
    assert report.training_episode_ids.isdisjoint(report.validation_episode_ids)
    assert report.training_episode_ids.isdisjoint(report.test_episode_ids)
    assert report.validation_episode_ids.isdisjoint(report.test_episode_ids)
    assert len(report.dataset_fingerprint) == 64
    assert report.baseline_test_mse >= 0
    assert report.candidate_test_mse >= 0
    assert all(torch.equal(old, new) for old, new in zip(before, baseline.parameters()))
    assert report.candidate_result.candidate_model is not baseline


def test_orchestrator_is_reproducible_for_same_inputs_and_seed():
    records = _episodes()
    config = TrainingRunConfig(seed=17, epochs=2, batch_size=8, min_verified_examples=1)
    torch.manual_seed(123)
    first_model = UELTransitionModel(hidden_dim=16)
    torch.manual_seed(123)
    second_model = UELTransitionModel(hidden_dim=16)
    first = run_training_orchestration(first_model, records, config=config)
    second = run_training_orchestration(second_model, records, config=config)
    assert first.dataset_fingerprint == second.dataset_fingerprint
    assert first.training_episode_ids == second.training_episode_ids
    assert first.validation_episode_ids == second.validation_episode_ids
    assert first.test_episode_ids == second.test_episode_ids
    assert first.baseline_test_mse == second.baseline_test_mse
    assert first.candidate_test_mse == second.candidate_test_mse


def test_unverified_experiences_are_excluded():
    records = _episodes()
    first = records[0]
    records[0] = Experience(
        previous_state=first.previous_state,
        action=first.action,
        predicted_state=first.predicted_state,
        observed_state=first.observed_state,
        verified=False,
        episode_id=first.episode_id,
    )
    report = run_training_orchestration(
        UELTransitionModel(hidden_dim=16),
        records,
        config=TrainingRunConfig(epochs=1, min_verified_examples=1),
    )
    assert report.excluded_unverified == 1
    assert report.training_examples + report.validation_examples + report.test_examples == len(records) - 1


def test_report_does_not_automatically_promote_candidate():
    report = run_training_orchestration(
        UELTransitionModel(hidden_dim=16),
        _episodes(),
        config=TrainingRunConfig(epochs=1, min_verified_examples=1),
    )
    assert report.candidate_result.candidate_model is not None
    assert not hasattr(report, "promote")


def test_registry_write_requires_explicit_opt_in_and_records_completed_run(tmp_path):
    registry = JsonlExperimentRegistry(tmp_path / "experiments.jsonl")
    report = run_training_orchestration(
        UELTransitionModel(hidden_dim=16),
        _episodes(),
        config=TrainingRunConfig(seed=23, epochs=1, min_verified_examples=1),
        experiment_registry=registry,
    )

    records = registry.read_all()
    assert len(records) == 1
    record = records[0]
    assert record.dataset_fingerprint == report.dataset_fingerprint
    assert record.seed == report.config.seed
    assert dict(record.example_counts)["training"] == report.training_examples
    assert dict(record.metrics)["baseline_test_mse"] == report.baseline_test_mse
    assert dict(record.metrics)["candidate_test_mse"] == report.candidate_test_mse
    assert record.eligible_for_staging == report.eligible_for_staging
