# Source Reliability Engine v1

## Inputs

A SourceEvidence record names a source, unique evidence ID, reviewer, outcome
(`supported` or `refuted`), and an explicit independent-review flag.
The flag is an assertion supplied by the caller; this library cannot verify
the reviewer’s independence or the quality of the adjudication.

## Estimation

Only independently reviewed records are counted. Duplicate evidence IDs are
rejected globally. For each source, the module reports reviewed/support/refute
counts, excluded unreviewed count, a Beta(1,1)-smoothed posterior mean, and a
95% Wilson interval for the observed support fraction.

The posterior mean and Wilson interval answer different statistical questions.
Neither is a guarantee of future accuracy. Small samples should produce wide
uncertainty intervals. A source with no reviewed evidence is reported with a
neutral prior mean and the full [0, 1] Wilson interval; it must not be treated
as established reliable.

## Safeguards and limitations

- Source self-review is rejected.
- Unreviewed evidence never changes the score.
- Evidence IDs cannot be double-counted in one assessment.
- Scores are descriptive and are not automatically applied to claim
  confidence, ranking, filtering, or model training.
- Correlated reports, shared upstream data, reviewer bias, time drift, and
  adversarial manipulation are not modelled.
- The module does not fetch sources, adjudicate truth, or verify reviewer
  independence. Those require an auditable external review process.
