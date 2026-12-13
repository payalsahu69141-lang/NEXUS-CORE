# Ordered History / Recurrent Memory Experiment v1

## Research question

Can an order-sensitive learned history encoder retain information that a fixed arithmetic-mean memory summary discards?

## Task construction

Each synthetic episode contains two observations, 20 and 80, in one of two orders. The final target depends on which event occurred second. Both orders contain the same values, so an unordered mean summary is identical. Current state and action are also held constant. Episode IDs are disjoint across train, validation, and test.

This is a deliberately narrow diagnostic task, not a real-world environment or evidence of general intelligence.

## Compared models

- **Mean-memory baseline:** existing `UELTransitionModel` with arithmetic mean of up to five previous observations.
- **Recurrent model:** `UELSequenceModel`, which encodes the ordered sequence of previous observations with a GRU before predicting the next state.

Both use the same training examples, episode splits, loss, optimizer family, batch size, learning rate, and seed. Parameter counts differ and are reported as an experimental limitation.

## Metrics

The experiment reports overall held-out MSE and MSE on the final order-sensitive record of each test episode. The order-probe score is the primary diagnostic; overall score includes early steps that do not require long history.

## Interpretation limits

- This experiment tests order sensitivity on a synthetic sequence, not broad reasoning.
- One seed is not enough for a robust performance claim; repeat across multiple seeds before drawing conclusions.
- The recurrent model has more temporal capacity and may have a parameter-count advantage.
- No active production model is replaced or promoted.
- No real-world data, external actions, or autonomous learning are involved.
