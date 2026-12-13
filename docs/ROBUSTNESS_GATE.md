# Regression & Robustness Gate

The robustness gate evaluates a validation-eligible candidate on a separate,
untouched test split. It compares candidate and baseline on aggregate MSE and
on every action in the model's action vocabulary.

## Checks

- Verified test records only.
- Test episode IDs disjoint from both candidate training and validation IDs.
- Minimum overall and per-action test sample counts.
- Aggregate and per-action relative regression bounded by a configurable
  tolerance (initial default: 5%).

The gate is evidence reporting only. Passing does not prove generalization,
and does not promote or deploy a candidate. Keep the test set untouched while
developing; repeated-seed and new-condition evaluations remain necessary.
