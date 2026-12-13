# Knowledge & Controlled Intervention Engine

## Knowledge records

The initial knowledge graph stores claims as immutable records containing
subject, relation, object, source, confidence, and verification status.
Conflicting objects for the same subject/relation are retained and surfaced;
the system does not silently choose one or treat confidence as truth.

## Controlled intervention analysis

The paired-effect estimator compares verified treatment/control records with
approximately matched initial states and contexts. It reports a mean outcome
difference only when the configured minimum number of pairs is available.

This is a narrow experimental estimator. It does not infer causation from
passive observations, establish causality outside the recorded setup, or
replace randomized and carefully controlled experiments. Matching tolerance
and sample count must be justified for each domain.

## Current limitations

- No persistent database or external knowledge ingestion is connected yet.
- Confidence is supplied by the evidence pipeline; it is not calibrated yet.
- No automatic fact checking or source ranking is claimed.
- Matching is greedy and intended for small controlled experiments.
- This module does not update neural model weights.
