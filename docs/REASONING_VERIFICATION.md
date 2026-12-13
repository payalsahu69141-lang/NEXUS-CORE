# Reasoning Verification Engine v1

## Purpose

This module compares explicit hypothesis values with observations that have been independently reviewed. It produces transparent evidence classifications and preserves uncertainty.

## Input record

Each `VerificationEvidence` contains a hypothesis ID, expected value, observed value, evidence ID, source label, and caller-supplied independent-review flag.

Values are normalized only by case folding and whitespace normalization before exact comparison. This is appropriate for simple categorical claims, not arbitrary natural-language entailment or numerical tolerance.

## Classification

- `supported`: reviewed evidence meets both configured thresholds and every reviewed observation matches the expected value.
- `refuted`: reviewed evidence meets both thresholds and every reviewed observation conflicts with the expected value.
- `conflicted`: reviewed evidence contains both matching and conflicting observations.
- `inconclusive`: there is insufficient reviewed evidence or source coverage.

Defaults require at least two reviewed records from at least two distinct source labels. These are initial engineering thresholds, not statistically validated settings.

## Safety and interpretation limits

- A `supported` result means only that the supplied reviewed records agree with the hypothesis under exact normalized comparison. It is not proof of objective truth.
- The `independently_reviewed` flag is caller-supplied and is not externally authenticated.
- Distinct source labels do not guarantee independent upstream evidence.
- The engine does not browse, contact sources, infer missing observations, modify claims, train model weights, or promote hypotheses automatically.
- Mixed evidence is surfaced as `conflicted`; no winner is selected.
- Natural-language semantic matching, calibrated confidence, numerical tolerance, and reviewer identity verification are future research topics.

## Tests

`tests/test_reasoning_verification.py` covers support, conflict, inconclusive cases, unreviewed exclusion, source coverage, duplicate IDs, threshold validation, and multiple hypotheses.
