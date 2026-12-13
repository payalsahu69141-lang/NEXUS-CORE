# Delayed Sequence Generalization v1

## Question

Can the recurrent ordered-history model retain the order of two events across a delay longer than the delays seen during training?

## Task design

- Each episode contains two event tokens: 20 and 80.
- The final target encodes which token arrived first.
- Training and validation episodes contain zero or one neutral event between the two event tokens.
- Test episodes contain a three-step neutral delay, producing six-step episodes.
- Every split uses distinct episode IDs. Event order is balanced within each split.
- The current state and action are held constant, so the final target must be inferred from ordered episode history rather than the current state or action.

## Comparison

- Mean-memory baseline: a feed-forward transition model receiving the average of up to five prior observations.
- Recurrent model: a GRU encoder receiving the ordered prefix history, with capacity for up to eight prior observations.
- Both models train on the same training episodes. Metrics are computed only on the final transition of each validation/test episode.

## Metrics

The report includes final-step normalized MSE for validation and held-out longer-delay test episodes. A negative recurrent-minus-baseline test difference favors the recurrent model.

## Limitations

This is a small synthetic diagnostic, not a broad sequence benchmark. The longer test delay is a controlled distribution shift; success does not establish general reasoning or long-term memory. Hyperparameters and seeds must be varied, and a separate untouched holdout should be retained for confirmatory evaluation. No model is automatically selected, promoted, or deployed.
