# Weather Quality Diagnostics v1

This module provides two descriptive checks:

- `assess_weather_location` validates coordinate ranges and calculates great-circle distance between requested coordinates and the grid-cell coordinates returned by a provider. Its tolerance is a caller-selected screening threshold, not a statement about provider accuracy.
- `compare_hourly_series` aligns two timestamp-to-value series in UTC and reports overlap, unmatched timestamps, mean absolute difference, maximum absolute difference, and the count within a caller-selected tolerance.

## Important limits

- A coordinate match does not prove that the returned value is accurate or station-observed.
- A numerical comparison does not prove that two sources are independent, equally reliable, or correct.
- Tolerances must be selected for the variable and units being compared.
- No evidence is accepted, rejected, or modified by these functions.
- No network requests or model training occur.

## Example

```python
from nexus_core.weather_quality import assess_weather_location

result = assess_weather_location(
    23.2599, 77.4126,
    23.2337, 77.4528,
    tolerance_km=5.0,
)
print(result.distance_km, result.within_tolerance)
```


## Source freshness gate v1

Example:

    from nexus_core.weather_quality import assess_source_freshness
    result = assess_source_freshness(
        source_updated_at="2026-12-15T04:30:00Z",
        fetched_at="2026-12-15T05:00:00Z",
        max_age_seconds=3600,
    )

The gate compares the data snapshot's own update timestamp with the fetch
 timestamp. Do not substitute a catalogue-page update timestamp for the
 snapshot timestamp. Negative age is flagged as future-dated; age above the
 caller-selected threshold is stale. Both fail the freshness check.

A passing result is only timestamp screening. It does not establish accuracy,
 completeness, station provenance, source independence, or permission to train.
 Human review and existing evidence acceptance remain required. No network
 access or model training occurs.
