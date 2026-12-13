# EAM Candidate Adaptation Gate

The current EAM score prioritizes experiences for review. It does not perform
online gradient updates. Candidate adaptation is a separate, controlled stage.

## Gate sequence

1. Build a candidate from an explicitly selected training snapshot.
2. Evaluate baseline and candidate on the same held-out validation episodes.
3. Count only verified validation examples.
4. Require a minimum sample count and a configurable relative MSE improvement.
5. Mark a passing candidate as eligible for staging, not production.
6. Require explicit human approval before any production promotion.

Lower validation MSE is better for the current state-transition task. The
default 1% threshold is an initial engineering setting, not a statistically
validated universal threshold.

## Evaluation discipline

- Keep test episodes untouched until final reporting.
- Compare candidates on identical validation episodes.
- Preserve the previous stable checkpoint.
- Record dataset version, model version, seed, metrics, and review decision.
- A failed candidate is rejected; it does not overwrite the baseline.
- This gate does not establish general intelligence or research novelty.

## Current limitation

The gate accepts measured metrics and verified-example counts. Wiring it to a
checkpoint registry, dataset provenance store, and statistical uncertainty
analysis is a later milestone. Until then, results require careful manual
recordkeeping.
