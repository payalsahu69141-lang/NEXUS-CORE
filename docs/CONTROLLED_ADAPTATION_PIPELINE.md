# Controlled Learning & Adaptation Pipeline

The `adaptation_pipeline` module builds a candidate model without changing the
active baseline model.

## Flow

1. The caller explicitly supplies reviewed training and validation experiences.
2. Both splits must contain verified records only.
3. Training and validation episode IDs must be disjoint to reduce episode leakage.
4. The baseline is copied twice: one immutable evaluation snapshot and one
   isolated candidate to train.
5. Both models are evaluated on the same held-out validation records.
6. The existing evidence gate checks the minimum verified-example count and
   relative validation-MSE improvement.
7. The result is returned for human review. This module does not promote,
   deploy, persist, or replace any production model.

## Important limits

- The validation threshold and minimum sample count are initial engineering
  defaults, not statistically validated guarantees.
- A validation improvement does not prove general intelligence or robust
  generalization. A separate untouched test set and repeated-seed experiments
  are still required before research claims.
- The caller is responsible for reviewing provenance and selecting splits
  before passing records. The pipeline does not automatically drain the EAM
  review queue.
- Candidate weights remain isolated in the returned result. Human approval
  must be handled by a separate, explicit promotion workflow.
