# Weather Quality Diagnostics v1

This module provides descriptive checks:

- `assess_weather_location` validates coordinate ranges and calculates great-circle distance between requested coordinates and the grid-cell coordinates returned by a provider. Its tolerance is a caller-selected screening threshold, not a statement about provider accuracy.
- `compare_hourly_series` aligns two timestamp-to-value series in UTC and reports overlap, unmatched timestamps, mean absolute difference, maximum absolute difference, and the count within a caller-selected tolerance.
- `assess_source_freshness` compares an explicitly supplied data-snapshot update timestamp with a fetch timestamp and flags stale or future-dated metadata.

## Workflow integration

`PersistentWeatherWorkflow.assess_freshness(...)` exposes the freshness diagnostic at the ingestion-workflow layer. Example:

```python
result = workflow.assess_freshness(
    source_updated_at="2026-12-15T04:30:00Z",
    fetched_at="2026-12-15T05:00:00Z",
    max_age_seconds=3600,
)
print(result.is_fresh, result.age_seconds)
```

The caller must provide the actual data snapshot update time. Do not substitute
`collected_at`, `observed_at`, or a catalogue-page update timestamp. The
Open-Meteo Archive response used by the current adapter does not provide a
snapshot-update timestamp, so this workflow cannot infer freshness for that
source automatically. In that case, leave the freshness assessment unavailable
rather than inventing a timestamp.

The assessment is report-only: it does not block imports, change evidence status,
or make review decisions. Imported evidence remains pending until an explicit
human review event is recorded.

## Important limits

- A coordinate match does not prove that a returned value is accurate or station-observed.
- A numerical comparison does not prove that two sources are independent, equally reliable, or correct.
- Tolerances must be selected for the variable and units being compared.
- A passing freshness check is only timestamp screening; it does not establish accuracy, completeness, station provenance, source independence, or permission to train.
- No evidence is accepted or rejected by these diagnostics.
- No network requests or model training occur.
