# Experiment Comparison Engine v1

## Purpose

Compare completed experiment metadata using a named metric. The default is
`candidate_validation_mse`, so exploratory comparisons do not start by
optimizing repeatedly against the held-out test set.

## Comparability checks

Every run must have:
- The same SHA-256 dataset fingerprint.
- Identical training, validation, and test episode-ID partitions.
- The requested metric recorded as a finite number.
- A unique run ID.

Seeds and training configurations may differ. The report orders metric values,
assigns competition ranks for ties, and reports each run's distance from the
best observed value. "Best observed" describes only the requested metric; it
does not establish general model quality or staging eligibility.

## Example

```python
from nexus_core.experiment_comparison import compare_experiment_runs
from nexus_core.experiment_registry import JsonlExperimentRegistry

registry = JsonlExperimentRegistry("artifacts/experiment-runs.jsonl")
report = compare_experiment_runs(registry.read_all())

for row in report.comparisons:
    print(row.run_id, row.rank, row.value, row.delta_from_best)
```

For a metric where larger values are better, pass
`lower_is_better=False`.

## Safeguards and interpretation

- This module compares recorded numbers only; it does not load model weights.
- It never selects, promotes, or deploys a candidate.
- Identical episode splits and dataset fingerprints improve comparability but
  do not prove data quality or eliminate every experimental confound.
- Repeatedly comparing runs on the same test metric can lead to test-set
  overfitting. Keep validation metrics for iteration and reserve an untouched
  final test set for confirmatory evaluation.
- A lower validation MSE on this synthetic or limited testbed is not evidence
  of general intelligence or broad real-world capability.
