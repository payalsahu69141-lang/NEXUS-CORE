# Knowledge & Controlled Intervention Engine

## Knowledge records

The initial knowledge graph stores claims as immutable records containing
subject, relation, object, source, confidence, and verification status.
Conflicting objects for the same subject/relation are retained and surfaced;
the system does not silently choose one or treat confidence as truth.

## Controlled intervention analysis

The paired-effect estimator compares verified treatment/control records with
approximately matched initial states and contexts. Candidate pairs are ranked
by normalized starting-condition distance, then selected one-to-one so the
closest available pairs are preferred. The report includes the mean outcome
difference, sample standard deviation, standard error, matched-pair count, and
mean matching distance.

The uncertainty summaries describe only the selected matched pairs. They are
not a confidence interval, do not account for unmeasured confounding, and do
not establish causal identification.

## Current limitations

- The matching procedure is deterministic greedy selection, not a globally
  optimal assignment solver.
- Matching tolerances and minimum sample counts require domain-specific
  justification.
- No randomization or blinding protocol is enforced by the software.
- No persistent database or external knowledge ingestion is connected yet.
- Confidence is supplied by the evidence pipeline; it is not calibrated yet.
- No automatic fact checking or source ranking is claimed.
- This module does not update neural model weights.
