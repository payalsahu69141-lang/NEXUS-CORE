# Real-World Evidence Ingestion v1

## Purpose

This module is the first data boundary for moving NEXUS-CORE beyond synthetic
simulator-only experiments. It normalizes externally collected observations
from caller-supplied JSONL or CSV into immutable, provenance-bearing records.

## Supported fields

Required columns/JSON keys:

- `subject`: entity or measured item
- `relation`: measurement/attribute name
- `value`: scalar value represented as text
- `source_name` and `source_uri`: origin information
- `collected_at`: timezone-aware ISO-8601 collection timestamp

Optional: `evidence_id`, `unit`, and `observed_at`.

If no evidence ID is supplied, a deterministic ID is generated from the
normalized content SHA-256. Imports are bounded to 5 MiB and 10,000 records.
Duplicate IDs, unknown fields, malformed records, and naive timestamps fail
closed.

## Review lifecycle

Every imported record starts as **pending**. A separate `EvidenceReview`
event records an explicit accepted/rejected decision, reviewer, timestamp,
and optional notes. Evidence and review events are append-only in the
in-memory ledger. A review decision is not an automatic claim that the source
is universally reliable; it records that a reviewer assessed that item.

## Safety and limitations

- This module parses supplied text; it does not fetch URLs or execute content.
- Source URI is provenance metadata, not proof of authenticity.
- SHA-256 identifies normalized content; it does not establish truth.
- Importing data never marks it verified and never trains or changes weights.
- Domain-specific schema validation, source authentication, persistent storage,
  and independent review workflows are later tasks.
- Do not ingest personal, confidential, or sensitive data without a lawful
  basis and appropriate safeguards.

## API sketch

```python
from nexus_core.evidence_ingestion import EvidenceLedger, parse_jsonl

records = parse_jsonl(open("observations.jsonl", encoding="utf-8").read())
ledger = EvidenceLedger()
ledger.add_many(records)
# Each record remains pending until explicitly reviewed.
```
