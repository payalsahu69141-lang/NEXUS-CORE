# Multi-Task Sequence Benchmark v1

## Purpose

This benchmark compares the existing mean-memory baseline and GRU ordered-history
model on two distinct synthetic sequence families:

1. **Delayed order:** event order determines a final target; test episodes have
   a longer neutral delay than training episodes.
2. **Variable token:** event values are freshly sampled per episode and the
   final target depends on the first event; test episodes also use a longer delay.

For each family, each architecture is trained independently on that family's
training split. Within a run, both architectures receive the same train,
validation, and held-out test episodes. Model seeds are paired across the two
architectures.

## Report

The evaluator returns per-family mean test MSE for both architectures, the
recurrent-minus-baseline difference (negative favors the recurrent model), and
the number of recurrent wins. It also reports the aggregate mean difference and
win rate across all family/seed comparisons.

## Interpretation limits

This is a **multi-task robustness benchmark**, not cross-task transfer learning:
weights are not carried from one family into another. Both task families are
synthetic and share a simplified state/action interface. A win on these tasks
does not establish general reasoning, real-world learning, or broad intelligence.
The aggregate is descriptive; seeds are not independent datasets and the win
rate is not a confidence interval. Preserve an untouched final dataset and add
more task families and stronger baselines before making broad claims.

The benchmark never selects, promotes, or deploys a model.
