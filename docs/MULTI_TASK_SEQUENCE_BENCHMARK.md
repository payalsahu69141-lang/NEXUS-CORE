# Multi-Task Sequence Benchmark v2

## Purpose

This benchmark compares the mean-memory baseline and GRU ordered-history model
on two synthetic sequence families:

1. **Delayed order:** event order determines a final target; test episodes have
   a longer neutral delay than training episodes.
2. **Variable token:** event values are freshly sampled per episode and the
   final target depends on the first event; test episodes use a longer delay.

For each family, each architecture is trained independently. Within a run,
both architectures receive the same family-specific train, validation, and
held-out test episodes. Model seeds are paired across the architectures.

## Metrics and evaluation discipline

The report now includes per-family validation MSE, recurrent-minus-baseline
validation differences, and validation win counts. These are the primary
descriptive comparison for research iteration.

Held-out test metrics remain separately reported as a confirmatory descriptive
result. Repeatedly inspecting test results and changing settings based on them
can overfit research decisions to the holdout; do not use test metrics for
hyperparameter tuning or model selection. Preserve a further untouched dataset
for a final independent evaluation.

Negative recurrent-minus-baseline differences favor the GRU. The win rates are
descriptive proportions across seeds, not confidence intervals or proof of
statistical significance.

## Interpretation limits

This is a **multi-task robustness benchmark**, not cross-task transfer learning:
weights are not carried from one family into another. Both task families are
synthetic and share a simplified state/action interface. A win on these tasks
does not establish general reasoning, real-world learning, or broad
intelligence. The benchmark never selects, promotes, or deploys a model.
