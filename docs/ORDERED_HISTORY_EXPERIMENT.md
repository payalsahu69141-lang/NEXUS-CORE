# Ordered History / Recurrent Memory Experiment v1

## Research question

Can an order-sensitive learned history encoder retain information that a fixed arithmetic-mean memory summary discards?

## Task construction

Each synthetic episode contains observations 20 and 80 in one of two orders, followed by an outcome that depends on the event order. Both orders contain the same values, so an unordered mean summary cannot distinguish them. Current state and action are held constant. Episode IDs are disjoint across train, validation, and test.

This is a deliberately narrow diagnostic task, not a real-world environment or evidence of general intelligence.

## Compared models

- **Mean-memory baseline:** existing `UELTransitionModel` with arithmetic mean of up to five previous observations.
- **Recurrent model:** `UELSequenceModel`, which encodes the ordered sequence of previous observations with a GRU before predicting the next state.

Both use the same training examples, episode splits, loss, optimizer family, batch size, learning rate, and seed. Parameter counts differ and are an experimental limitation.

## Metrics and evaluation protocol

The report includes validation MSE, held-out test MSE, and an order-probe MSE. The order probe now includes the complete ordered sequence for every selected probe episode. This is important: evaluating only the final row would omit the preceding events when history is reconstructed and would silently turn the recurrent probe into a zero-history test.

Validation is reported separately and is not used to tune hyperparameters inside this experiment. Test metrics remain reporting-only. Repeat across multiple seeds before drawing conclusions.

## Interpretation limits

- This experiment tests order sensitivity on a synthetic sequence, not broad reasoning.
- One seed is not enough for a robust performance claim; repeat across multiple seeds before drawing conclusions.
- The recurrent model has more temporal capacity and may have a parameter-count advantage.
- No active production model is replaced or promoted.
- No real-world data, external actions, or autonomous learning are involved.
