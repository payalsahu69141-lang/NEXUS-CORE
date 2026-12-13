# Weather Dataset Builder v1

## Purpose

The builder converts explicitly reviewed hourly weather evidence into typed
examples suitable for later experiments. It is a dataset-construction layer,
not a trained weather model.

## Review gate and provenance

Only evidence whose latest review event is `accepted` is included. Pending
and rejected records are excluded and counted. Unsupported relations are
skipped and counted. Every output example retains its source evidence IDs,
grid-cell subject, and observation time. A review event records a human
decision; it does not prove that a source is universally correct.

## Supported variables and units

- `temperature_2m`: `°C`
- `precipitation`: `mm`
- `relative_humidity_2m`: `%`

Values must be finite. Humidity must be in the 0–100% range and precipitation
must be non-negative. Unit conversion is deliberately not implicit; unexpected
units fail validation.

## Missing data and episodes

Rows are grouped by grid-cell subject and exact hourly timestamp. Missing
variables remain `None` and are named in `missing_variables`; no silent
imputation is performed. Duplicate measurements for the same variable, grid
cell, and hour are rejected. A gap greater than one hour starts a new episode.
Episode identifiers are regenerated at partition boundaries so an episode
cannot span training, validation, and test.

## Leakage-safe chronological splits

The split is based on sorted distinct timestamps, not random rows or shuffled
episodes. All grid cells at a given timestamp stay in the same partition.
Training timestamps precede validation timestamps, which precede test
timestamps. At least three distinct timestamps are required. The held-out test
partition must remain reserved for final evaluation.

## Limitations

- This module does not fetch the API, authenticate sources, or persist data.
- It does not train a predictor or update NEXUS-CORE model weights.
- Open-Meteo historical products may be reanalysis/model-derived, not direct
  weather-station measurements. Do not call them ground truth.
- The builder does not automatically merge different grid cells or perform
  unit conversions, interpolation, or imputation.
