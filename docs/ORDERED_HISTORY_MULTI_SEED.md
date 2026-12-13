# Ordered-History Multi-Seed Evaluation v1

## Purpose

Repeat the recurrent GRU versus arithmetic-mean memory comparison across multiple initialization/training seeds while holding the generated episode splits fixed.

## Protocol

- Each seed trains both model variants on the same training episodes.
- Validation and test episodes remain identical across variants and seeds.
- Validation MSE, test MSE, and full-history order-probe MSE are reported separately.
- The primary aggregate is recurrent test MSE minus mean-memory test MSE. Negative values favor the recurrent model.
- Report the number of seeds where recurrent test and order-probe MSE are lower, plus the population standard deviation of paired test differences.

## Interpretation

This is a repeatability check on one synthetic task, not a general intelligence benchmark. Seeds vary initialization and minibatch ordering, but the fixed dataset means this does not measure robustness to new task distributions. Repeatedly inspecting the same test set can cause test-set overfitting; reserve a separate untouched holdout for confirmatory evaluation.

The evaluator never selects, promotes, or deploys a model. A lower score on this task is not evidence of broad reasoning, language ability, or real-world competence.
