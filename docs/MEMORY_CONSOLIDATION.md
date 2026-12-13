# Memory Consolidation v1

## Goal

Convert repeated verified episodic observations into compact, reviewable
pattern candidates while preserving the original records and their provenance.

## Mechanism

The consolidate_experiences function groups verified experiences by action
and a configurable bucket of the previous state. For each group meeting
minimum record and distinct-episode support, it computes the mean observed
residual, sample dispersion, record count, distinct episode count and source
references.

Unverified records are excluded. Low-support groups are counted but not
promoted to candidates. Candidate ordering is deterministic.

## Confidence interpretation

The confidence_score is an engineering heuristic from support and residual
consistency. It is not a calibrated probability, truth score, causal estimate,
or guarantee of future performance. Repeated observations can share the same
bias or source and therefore are not necessarily independent evidence.

## Safety and provenance

- Original Experience records are never changed or deleted.
- Contradictory patterns remain separate when they occupy different groups;
  this v1 does not resolve semantic conflicts.
- No candidate is automatically inserted into KnowledgeGraph.
- Human review and independent evidence are required before any candidate is
  represented as a verified knowledge claim.
- The module does not train models or mutate model parameters.

## Limitations and next tests

This is a numeric synthetic-data consolidation baseline. It does not yet merge
across nearby state buckets, detect causal rules, or consolidate natural
language concepts. Evaluate precision/recall against labelled synthetic
patterns and test robustness to duplicated episodes, source bias and drift
before expanding the mechanism.
