# Adaptive Prediction Research v1

## Purpose

This experiment tests whether a candidate transition model benefits from
sampling verified training experiences in proportion to their prediction error.
It is a research comparison, not a claim of autonomous or general learning.

## Method

1. Keep the baseline model unchanged and snapshot it for candidate construction.
2. Compute per-example normalized MSE using **only verified training experiences**.
3. Convert losses to positive bounded weights using
   `(loss + epsilon) ** alpha`, then normalize the mean weight to 1.
4. Train an isolated candidate with weighted sampling with replacement.
5. Evaluate candidate eligibility on the separate validation split.
6. Use a separate untouched test split for confirmatory evaluation through the
   existing robustness gate.

Uniform sampling remains available by calling `build_candidate` without
sampling weights. The prioritized path is `build_prioritized_candidate`.

## Leakage and safeguards

- Validation and test experiences are never used to compute sampling weights.
- Training and validation episode IDs must be disjoint.
- The existing robustness gate requires test episode IDs to be disjoint from
  training and validation.
- Every training epoch draws the same number of samples as the training set,
  but weighted sampling is with replacement: some records may repeat and
  others may be absent in a given epoch.
- The baseline is not modified; candidates are isolated and never auto-promoted.
- Unverified experiences are rejected by the shared training tensor builder.

## Interpretation limits

High prediction error can reflect noise, distribution shift, missing context,
or incorrect observations—not necessarily useful learning signal. Prioritized
sampling may over-focus on outliers and reduce coverage. Compare it against a
uniform-sampling baseline across fixed seeds and report validation/test error,
action-wise metrics, and variability. No performance improvement is assumed.
