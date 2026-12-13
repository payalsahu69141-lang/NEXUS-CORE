# Open-Meteo Real-World Data Adapter v1

NEXUS-CORE now has a bounded, deterministic adapter for caller-supplied JSON
responses from the Open-Meteo Historical Weather API.

## Supported observations

- 2 m air temperature (`temperature_2m`)
- Preceding-hour precipitation (`precipitation`)
- 2 m relative humidity (`relative_humidity_2m`)

The adapter preserves the returned weather grid-cell coordinates, observation
timestamp, unit, collection timestamp, API source name, and exact request URI.
Null values are skipped. Arrays with mismatched lengths, non-finite numbers,
timezone-naive timestamps, API error payloads, and non-HTTPS/non-Open-Meteo
source URIs are rejected.

## Deliberate boundary

`parse_open_meteo_hourly` does not make network requests. A caller must obtain
the response separately and pass its JSON text plus the exact request URI and
collection timestamp. This keeps network access, retries, credentials, and
rate limiting outside the parser.

Imported records remain **pending** in the evidence ledger until a human
reviewer explicitly accepts or rejects them. A SHA-256 digest identifies
normalized content; it does not prove authenticity or correctness.

Open-Meteo historical weather products include reanalysis/model-derived data.
They are not equivalent to direct measurements from a local weather station.
The returned coordinates identify the selected grid cell, which can differ
from the requested coordinates. Do not describe these values as ground truth.

## Example request shape

Use the Historical Weather API archive endpoint with latitude, longitude,
start_date, end_date, hourly variables, and a named timezone. Request an
ISO-8601 time representation with an explicit UTC offset so observation times
remain unambiguous. For Bhopal-area research, supply the intended coordinates
explicitly rather than silently assuming the user's current location.

Official documentation: https://open-meteo.com/en/docs/historical-weather-api

## Next validation stage

Before training any predictor, collect a documented date range, retain the
original response, record the exact request URI and collection time, inspect
missingness and units, review the source limitations, and create episode-safe
train/validation/test splits. Forecast evaluation must compare predictions
against a separately held-out time period; random row splitting would leak
temporal information.
