# Contradiction Resolution v1

## Purpose

Classify conflicting claims into review queues without deciding which claim is
true. The resolver is deliberately conservative and deterministic.

## Categories

- `verification_disagreement`: at least one claim is verified and at least
  one is not.
- `competing_verified_claims`: multiple incompatible objects are all marked
  verified. This requires independent evidence or a controlled test.
- `confidence_disagreement`: claims are unverified but confidence scores
  differ by at least the configured threshold.
- `competing_unverified_claims`: incompatible unverified claims without a
  large confidence gap.

Each case retains the original immutable claims, counts distinct sources,
reports the confidence spread, and suggests a review action. Confidence and
verification labels are inputs, not independently validated facts.

## Non-goals and safeguards

The resolver does not rank a winner, alter confidence, verify sources, merge
claims, delete evidence, or update model weights. Multiple claims from one
source are not independent corroboration. A confidence gap is a triage signal,
not a truth score. Human review and independent evidence remain necessary.
