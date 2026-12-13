# Training Experiment Seed Analytics v1

## Purpose

This module summarizes metric variability across repeated training runs. It
answers a narrow question: how much did a selected metric vary when the same
recorded experiment setup was repeated with different random seeds?

## Comparability requirements

All records must have:
- the same dataset SHA-256 fingerprint;
- identical train, validation, and test episode IDs;
- identical recorded configuration values except the seed;
- unique run IDs and unique seeds;
- the requested finite metric.

The function reports run count, seed and run IDs, mean, median, population
standard deviation, minimum, maximum, and range.

## Interpretation limits

These are descriptive statistics, not a significance test or confidence
interval. A small standard deviation does not prove generalization, and a large
one does not identify its cause. The results depend on the chosen dataset,
episode split, metric, and recorded seeds. Repeatedly inspecting a test metric
can lead to holdout overfitting; prefer validation metrics for routine analysis
and preserve a final untouched test set for confirmatory evaluation.

This module does not train models, access model weights, choose a winner,
promote a candidate, or deploy anything.
