# Persistent Weather Evidence Store v1

## Purpose

Persists normalized weather evidence records in an append-only JSONL file.
It complements the persistent review store: evidence and human review history
can survive process restarts and be supplied to the weather experiment runner.

## API

- `JsonlWeatherEvidenceStore(path).append(record)`
- `append_many(records)` writes a validated batch and returns the total count.
- `read_all()` reloads records in insertion order.

## Integrity and limits

- Only immutable `EvidenceRecord` instances are accepted.
- Duplicate evidence IDs are rejected within a batch and against stored data.
- Reads validate exact fields, record structure, timestamps, and content hashes.
- The store is limited to 5 MiB and 10,000 records.
- Appends flush and fsync before returning.
- A batch is validated before any append is attempted.

## Limitations

- Local filesystem storage, intended for a single writer; concurrent writers
  require external locking.
- SHA-256 identifies normalized content but does not prove source authenticity
  or observation truth.
- Importing or storing evidence never accepts it for training. Each record
  remains pending until an explicit human review event is recorded separately.
- Keep evidence and review files backed up together.
