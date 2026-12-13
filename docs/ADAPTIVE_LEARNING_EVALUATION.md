# Adaptive Learning Evaluation v1

## Objective

Compare uniform sampling with error-prioritized sampling under paired random
seeds, identical baseline weights, and identical episode-level data splits.

## Procedure

For each seed, build one uniform candidate and one adaptive candidate from
independent copies of the same baseline. Adaptive weights are computed only
from verified training examples. Both candidates are assessed on the same
validation split. Test MSE is reported only after training and validation
decisions; it is not used to select a candidate or tune parameters.

The report includes per-seed validation/test MSE, mean test MSE for both
methods, their difference, the count of seeds where adaptive test MSE is lower,
and robustness-gate pass counts where validation eligibility permits a gate.

## Safeguards and limitations

- Train, validation and test episode IDs must be disjoint.
- No model is automatically selected, promoted, or deployed.
- Test metrics are reporting-only. Repeatedly changing the method after
  inspecting the same test set can overfit that holdout; reserve a fresh,
  untouched final test set for confirmatory results.
- Paired seeds reduce one source of comparison noise but do not cover all
  initializations, data-generation randomness, or environment variation.
- Lower test MSE on this synthetic benchmark is not proof of general
  intelligence or real-world performance.
