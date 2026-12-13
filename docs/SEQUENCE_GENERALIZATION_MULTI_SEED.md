# Delayed Sequence Generalization: Multi-Seed Evaluation

## Protocol

The multi-seed evaluator repeats the delayed-sequence experiment using the same fixed train, validation, and longer-delay test episodes for each seed. Within each seed, the mean-memory baseline and GRU model receive identical training examples and evaluation episodes.

## Reported metrics

- Per-seed validation and test final-step normalized MSE for both models.
- Recurrent-minus-baseline test MSE difference (negative favors recurrent).
- Mean and population standard deviation of paired test differences.
- Number of seeds in which the recurrent model has lower test MSE.

## Interpretation and limitations

This measures sensitivity to initialization and training order on one synthetic task and one fixed data split. Seeds are not independent datasets, so the spread is not a confidence interval and does not establish broad generalization. A separate untouched dataset, more varied task families, and stronger baselines are required for confirmatory claims. The evaluator never chooses or promotes a model.
