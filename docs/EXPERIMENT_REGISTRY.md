# Experiment Registry v1

## Purpose

The registry preserves the provenance of completed NEXUS-CORE training runs so
results can be inspected and compared later.

## Captured fields

- Unique run ID and UTC creation timestamp.
- SHA-256 dataset fingerprint and random seed.
- Full training/split configuration.
- Train, validation, and test example counts.
- Sorted episode IDs for each split.
- Baseline and candidate validation/test MSE.
- Validation-based staging eligibility and excluded unverified-record count.

## API

```python
from nexus_core.experiment_registry import (
    ExperimentRunRecord,
    JsonlExperimentRegistry,
)

record = ExperimentRunRecord.from_training_report(training_report)
registry = JsonlExperimentRegistry("artifacts/experiment-runs.jsonl")
registry.append(record)
records = registry.read_all()
```

The JSONL file is append-only through this API. Duplicate run IDs are rejected;
corrupt records fail loudly with a line number. Use one writer at a time. Back up
the file as part of normal project data management.

## Safeguards and limits

- The registry stores metadata only; it does not store model weights.
- Recording a run does not approve, promote, or deploy its candidate.
- `eligible_for_staging` is a validation-gate result, not authorization.
- A fingerprint helps identify the exact ordered learning data; it does not
  prove that the source data is accurate or trustworthy.
- The registry is local JSONL storage, not a database or multi-writer service.
