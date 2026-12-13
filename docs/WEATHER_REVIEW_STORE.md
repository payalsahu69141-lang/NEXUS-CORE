# Persistent Weather Review Store v1

## Purpose
Stores human review decisions in an append-only JSONL file so review history
survives process restarts and can be supplied to the weather experiment runner.

## Safety and integrity properties
- Only EvidenceReview events can be appended.
- Each event must reference an evidence ID supplied by the caller.
- Historical decisions are retained; a later event does not overwrite an
  earlier event. Dataset construction uses the latest event per evidence ID.
- Reads validate every JSONL record and enforce 5 MiB / 10,000-event limits.
- Appends flush and fsync the file before returning.

## Limitations
- Local filesystem storage, not a cloud database.
- Designed for a single writer; concurrent writers need external locking.
- A stored review is an auditable human decision, not proof that a source or
  observation is true.
- Keep backups of the evidence and review files together. Do not edit history
  manually; append a new review event to correct a decision.
