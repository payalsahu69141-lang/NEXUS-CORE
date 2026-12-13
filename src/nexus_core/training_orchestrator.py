"""End-to-end, leakage-aware orchestration for one UEL training run."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Sequence

from .adaptation_pipeline import CandidateBuildResult, build_candidate
from .data_pipeline import ExperienceSplits, prepare_experience_splits
from .experience import Experience
from .experiment_registry import ExperimentRunRecord, JsonlExperimentRegistry
from .model import UELTransitionModel
from .training import evaluate_model


@dataclass(frozen=True)
class TrainingRunConfig:
    """Explicit settings captured for a reproducible candidate run."""

    seed: int = 7
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-3
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    min_verified_examples: int = 20
    min_relative_improvement: float = 0.01
    device: str = "cpu"


@dataclass(frozen=True)
class TrainingRunReport:
    """Candidate, validation decision, final held-out metrics and provenance."""

    candidate_result: CandidateBuildResult
    baseline_test_mse: float
    candidate_test_mse: float
    training_examples: int
    validation_examples: int
    test_examples: int
    excluded_unverified: int
    training_episode_ids: frozenset[str]
    validation_episode_ids: frozenset[str]
    test_episode_ids: frozenset[str]
    dataset_fingerprint: str
    config: TrainingRunConfig

    @property
    def eligible_for_staging(self) -> bool:
        return self.candidate_result.decision.eligible_for_staging


def _fingerprint(records: Sequence[Experience]) -> str:
    """Hash ordered learning-relevant content, excluding volatile timestamps."""
    payload = [
        {
            "episode_id": item.episode_id,
            "previous_state": item.previous_state,
            "action": item.action,
            "predicted_state": item.predicted_state,
            "observed_state": item.observed_state,
            "context": item.context,
            "source": item.source,
            "model_version": item.model_version,
            "verified": item.verified,
        }
        for item in records
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_training_orchestration(
    baseline_model: UELTransitionModel,
    experiences: Sequence[Experience],
    *,
    config: TrainingRunConfig | None = None,
    experiment_registry: JsonlExperimentRegistry | None = None,
) -> TrainingRunReport:
    """Run a leakage-aware candidate experiment and optionally record its metadata.

    Passing an experiment_registry explicitly opts in to a durable append-only
    metadata write after all training and held-out evaluation stages succeed.
    With no registry, this function performs no filesystem writes. No promotion
    or deployment is performed in either mode.
    """
    settings = config or TrainingRunConfig()
    splits: ExperienceSplits = prepare_experience_splits(
        experiences,
        train_fraction=settings.train_fraction,
        validation_fraction=settings.validation_fraction,
        test_fraction=settings.test_fraction,
        seed=settings.seed,
    )
    candidate_result = build_candidate(
        baseline_model,
        splits.training,
        splits.validation,
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        seed=settings.seed,
        device=settings.device,
        min_verified_examples=settings.min_verified_examples,
        min_relative_improvement=settings.min_relative_improvement,
    )

    # Test metrics are computed only after validation-based eligibility is fixed.
    baseline_test_mse = evaluate_model(
        candidate_result.baseline_model_snapshot, splits.test, device=settings.device
    )
    candidate_test_mse = evaluate_model(
        candidate_result.candidate_model, splits.test, device=settings.device
    )

    report = TrainingRunReport(
        candidate_result=candidate_result,
        baseline_test_mse=baseline_test_mse,
        candidate_test_mse=candidate_test_mse,
        training_examples=len(splits.training),
        validation_examples=len(splits.validation),
        test_examples=len(splits.test),
        excluded_unverified=splits.excluded_unverified,
        training_episode_ids=splits.training_episode_ids,
        validation_episode_ids=splits.validation_episode_ids,
        test_episode_ids=splits.test_episode_ids,
        dataset_fingerprint=_fingerprint(experiences),
        config=settings,
    )

    # Persistence is opt-in and occurs only after the complete report exists.
    if experiment_registry is not None:
        record = ExperimentRunRecord.from_training_report(report)
        experiment_registry.append(record)

    return report
