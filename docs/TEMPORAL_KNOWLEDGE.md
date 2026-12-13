# Temporal Knowledge Engine v1

## Two time dimensions

Each immutable TemporalClaim separates:

- `recorded_at`: when the system received/stored the evidence.
- `valid_from` and optional `valid_until`: when the claim says it applies.

All timestamps must be timezone-aware. Intervals are half-open:
`valid_from <= time < valid_until`.

## Supersession

A later record may explicitly list earlier evidence IDs in `supersedes`.
Supersession is append-only metadata; old records remain available in history.
It is effective for current views from the newer record's `valid_from`, not
merely from the time it was recorded. Supersession does not independently prove
that the new claim is true.

## Queries

- `history_for` returns all records for a subject/relation in temporal order.
- `view_at` returns records visible at a query time with validity and
  supersession metadata separated.
- `active_at` returns records whose validity interval is active and which
  have not been superseded as of the query time.

## Safeguards and limitations

The store rejects duplicate evidence IDs, unknown supersession references,
self-supersession, invalid intervals and naive timestamps. It does not resolve
contradictions, validate external timestamps, infer expiry, or automatically
promote evidence. It is an append-only temporal record store, not a temporal
reasoner or truth oracle.
