# Unified UEL Benchmark v1

## Purpose

Provide one entry point for the three existing synthetic learning families:

1. **Delayed order** — delayed sequence generalization.
2. **Variable token** — variable-token sequence transfer.
3. **Ordered history** — compare a recurrent GRU history encoder with an arithmetic-mean memory baseline, including a full-history order probe.

## Protocol

- The first two families use the existing paired multi-task benchmark.
- Ordered history uses its existing repeated-seed evaluator and dedicated full-history probe.
- Each family has its own generated data and independently trained models. This is not cross-family weight transfer.
- Validation metrics are the primary comparison signal.
- Held-out test and order-probe metrics are reported as descriptive results; repeated inspection can overfit a holdout, so preserve a separate untouched confirmatory set.
- The runner does not select, promote, or deploy a model.

## Interpretation limits

All three families are synthetic, bounded research tasks. A positive result does not establish general reasoning, language ability, real-world learning, or intelligence. This composition runner is not a new model architecture and does not initiate training on real-world weather evidence.
