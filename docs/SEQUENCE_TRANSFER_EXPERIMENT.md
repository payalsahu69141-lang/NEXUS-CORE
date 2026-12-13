# Variable-Token Sequence Transfer v1

## Research question

Can an order-sensitive model preserve the value of the first event when event values vary between episodes and a longer neutral delay appears only at test time?

## Task

- Every episode receives two continuous-valued event tokens: one sampled from 10–40 and one from 60–90.
- The order alternates evenly between low-first and high-first.
- The final target's third state dimension equals the first event token.
- Training and validation use zero- or one-step neutral gaps.
- Held-out test episodes use a three-step neutral gap (six records per episode).
- Token values are freshly sampled across episodes; the model cannot solve the task by memorizing only two fixed token IDs.
- The current state and action remain fixed, so the final target must be recovered from ordered episode history.

## Comparison

- Mean-memory baseline: feed-forward transition predictor with a rolling average of prior observations.
- Recurrent model: GRU history encoder with up to eight prior observations.
- Both models use the same training episodes and are evaluated only at each episode's final record.

## Interpretation

A lower recurrent test MSE is evidence only for this particular synthetic transfer task. It does not establish broad sequence reasoning, causal understanding, or long-term memory. Repeat across seeds and task families, retain an untouched final holdout, and report null or negative results. The experiment does not automatically select, promote, or deploy a model.
