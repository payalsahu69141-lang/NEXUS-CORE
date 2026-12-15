# Bhopal Weather Acquisition Workflow

## Purpose

The manually triggered GitHub Actions workflow downloads a bounded historical
hourly weather window for the Bhopal grid location and stores normalized
observations as pending evidence. It does not commit collected data to the
repository and does not train model weights.

## Run from GitHub on Android

1. Open the repository's **Actions** tab.
2. Select **Bhopal weather data acquisition**.
3. Tap **Run workflow**.
4. Keep the default dates (2026-12-08 through 2026-12-14) or enter another
   valid date range no longer than 31 calendar days.
5. Open the completed run and download the
   `nexus-core-bhopal-weather-evidence` artifact.

## Fixed research location

- Label: Bhopal, Madhya Pradesh, India
- Request coordinates: latitude 23.2599, longitude 77.4126
- Variables: hourly 2 m temperature, precipitation, relative humidity
- Units: Celsius and millimetres; timestamps in GMT

The API may snap the request to a nearby model grid cell. The adapter records
the grid-cell coordinates returned by the API in each evidence subject.

## Evidence handling

The artifact contains `evidence.jsonl` and `reviews.jsonl`. Newly acquired
observations are pending; the review file starts empty. A human must inspect
the provenance and explicitly review observations before they are eligible
for the weather dataset builder. Review is an auditable decision, not proof
that the source is authentic or physically correct.

Open-Meteo historical values may be reanalysis/model-derived. They must not be
described as independent weather-station ground truth. The workflow uses a
fixed endpoint, bounded 31-day request, and existing 5 MiB response limit.
The artifact expires after 14 days. No data is written back to Git.

## Scope

This is a data-acquisition and evidence-persistence step only. It does not
train NEXUS-CORE model weights or establish predictive performance.
