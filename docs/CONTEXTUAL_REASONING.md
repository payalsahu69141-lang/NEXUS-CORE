# Contextual Reasoning Engine v1

## Purpose

This module groups temporally active evidence into competing hypotheses and
scores each record using explicit confidence, verification status and context
overlap. It is a transparent evidence-synthesis baseline, not a general
intelligence system or a truth verifier.

## Inputs and scoring

The caller supplies a TemporalKnowledgeBase, a subject/relation query, an
as-of timestamp, and optional context tags. Context metadata is attached to
evidence IDs separately so the immutable source claim is not rewritten.

Per-record heuristic:

`score = claim_confidence × verification_factor × Jaccard_context_match`

The verification factor is 1.0 for verified records and 0.5 otherwise.
When the query specifies context, records without context metadata are treated
as mismatches. Candidate scores are arithmetic means across their evidence.

## Outputs and safeguards

The report includes candidate values, evidence IDs, source provenance,
verified counts, mean context match, inactive/superseded counts, and a review
flag. Multiple candidate values are reported as competing hypotheses; the
module never silently chooses a winner or changes claim confidence.

Scores are ranking heuristics, not probabilities, calibrated confidence,
causal effects or guarantees. Context tags are caller-provided and can be
wrong or incomplete. Evidence independence, source reliability calibration,
and real-world truth still require separate evaluation and review.
