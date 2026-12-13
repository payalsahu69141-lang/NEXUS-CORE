# Training Orchestrator v1

## Purpose

The orchestrator connects the episode-safe data pipeline and isolated
candidate-training pipeline into one reproducible run. It can optionally send
the completed run's metadata to the append-only experiment registry.

## Run stages

1. Hash ordered input records for provenance (volatile timestamps excluded).
2. Exclude unverified records and split complete episodes into train, validation,
   and held-out test partitions.
3. Train an isolated candidate using training records only.
4. Compare baseline and candidate on validation data and calculate the existing
   eligibility decision.
5. Only after that decision is fixed, evaluate baseline and candidate once on
   the held-out test partition.
6. Return metrics, split identifiers, configuration, and dataset fingerprint.
7. If an experiment registry was explicitly supplied, append one metadata
   record after all preceding stages have completed successfully.

## Safeguards

- Episode IDs are disjoint across all three partitions.
- Unverified records are excluded.
- Test records are not passed to training or validation-based selection.
- The supplied baseline model is not modified.
- A validation pass means eligible for staging review only.
- Registry persistence is opt-in: no registry argument means no registry write.
- The registry stores run metadata only, not model weights.
- The orchestrator has no promotion, deployment, or device-action capability.
- The fingerprint is a reproducibility aid, not proof that data is truthful.

## API

Without persistence:

`run_training_orchestration(baseline_model, experiences, config=TrainingRunConfig(...))`

With explicit metadata persistence:

`run_training_orchestration(baseline_model, experiences, config=..., experiment_registry=JsonlExperimentRegistry("artifacts/experiment-runs.jsonl"))`

The returned `TrainingRunReport` includes candidate details, test MSEs,
example counts, episode IDs, configuration, and a SHA-256 dataset fingerprint.
When a registry is supplied, the completed run's provenance and metrics are
appended to it after evaluation succeeds.

This component is an experiment runner for the current small UEL transition
predictor. It is not a general-purpose foundation-model training system and
does not establish general intelligence.
