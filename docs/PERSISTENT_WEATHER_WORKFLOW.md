# Persistent Weather Workflow v1

## Purpose

Connects the existing weather import adapter, append-only evidence store,
human-review store, chronological dataset builder, and baseline experiment
runner into one restart-safe workflow.

## Basic usage

```python
from nexus_core.weather_workflow import PersistentWeatherWorkflow

workflow = PersistentWeatherWorkflow(
    "data/weather-evidence.jsonl",
    "data/weather-reviews.jsonl",
)

# payload is JSON already collected by the caller; no request is made here.
workflow.import_open_meteo(
    payload,
    source_uri="https://archive-api.open-meteo.com/v1/archive?...",
    collected_at="2025-01-02T00:00:00+00:00",
)

# Inspect pending records and make a deliberate human decision for each one.
for record in workflow.pending_records():
    workflow.review_evidence(
        record.evidence_id,
        decision="accepted",  # or "rejected"
        reviewer="human-reviewer",
        reviewed_at="2025-01-03T00:00:00+00:00",
        notes="Record-specific review notes.",
    )

report = workflow.run_experiment()
print(report.experiment_fingerprint)
print(report.baseline.mean_absolute_error_c)
```

## Supported imports

- `import_open_meteo(payload, source_uri=..., collected_at=...)`
- `import_jsonl(payload)`
- `import_csv(payload)`
- `import_records(records)`

All imports are caller-supplied. No network fetching is performed. Imported
records remain pending until an explicit review event is appended.

## Review and evaluation

- `records()` and `reviews()` reload persistent histories.
- `pending_records()` returns records that have no review event yet.
- `review_evidence(...)` appends an accepted or rejected human decision.
- `run_experiment()` reloads both stores and runs the existing chronological
  baseline experiment.
- A later review event becomes the latest decision; prior events remain in the
  audit history.

## Safety, integrity, and limitations

- Evidence and reviews are separate append-only JSONL files. Back them up
  together and use a single writer.
- Evidence is never automatically accepted. The caller must inspect provenance
  and decide whether each record is suitable for the experiment.
- A human review decision is not proof of truth or source authenticity.
- Open-Meteo archive values may be reanalysis/model-derived, not independent
  weather-station ground truth.
- The current experiment evaluates an untrained persistence baseline. This
  workflow does not train NEXUS model weights or prove real-world predictive
  accuracy.
