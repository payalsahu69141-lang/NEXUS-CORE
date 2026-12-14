# Open-Meteo Archive Client v1

## Purpose

Adds an explicit, bounded network client for the Open-Meteo Historical Weather
API and connects it to the persistent weather workflow. Network access happens
only when `fetch_and_import_open_meteo(...)` is called. The API endpoint is
fixed in code; arbitrary URLs are not accepted.

## Example

```python
from nexus_core.weather_workflow import PersistentWeatherWorkflow

workflow = PersistentWeatherWorkflow(
    "data/weather-evidence.jsonl",
    "data/weather-reviews.jsonl",
)

# Coordinates and dates must be chosen explicitly by the operator.
# This fetches no more than 31 calendar days for one grid location.
count = workflow.fetch_and_import_open_meteo(
    latitude=23.25,
    longitude=77.41,
    start_date="2025-01-01",
    end_date="2025-01-31",
)
print(f"Imported {count} pending evidence records")
```

The example coordinates are illustrative only; they are not a configured
project location. The returned count is the number of imported observations,
not a measure of model quality.

## Request and safety limits

- Fixed HTTPS endpoint: `archive-api.open-meteo.com/v1/archive`.
- One explicit coordinate pair per request.
- At most 31 calendar days per request.
- Only temperature, precipitation, and relative humidity hourly variables.
- GMT timestamps, Celsius temperature, and millimetres precipitation.
- Network timeout defaults to 15 seconds and is limited to 1–30 seconds.
- Response body is capped at 5 MiB.
- No automatic retry loop, arbitrary URL input, or background polling.
- All fetched records remain pending until a human review event is appended.

## Interpretation

Open-Meteo historical data can be reanalysis/model-derived and should not be
described as independent weather-station ground truth. Preserve the exact
request URI and collection timestamp. A review decision is an auditable
human judgement, not proof of source authenticity or physical truth.

This client only downloads and imports evidence. It does not train NEXUS model
weights. The current experiment remains the untrained persistence baseline.
