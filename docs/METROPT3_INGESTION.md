# MetroPT-3 Source Adapter v1

## Source facts

UCI lists MetroPT-3 as a multivariate time-series dataset with 1,516,948 rows,
15 sensor signals, timestamp and row index, spanning February–August 2020.
The official UCI page reports CC BY 4.0 and recommends the first month for
training and the remaining period for testing. Its metadata text contains
conflicting sampling-rate descriptions (1 Hz in one section and 0.1 Hz in
another). Therefore, do not assume a fixed cadence: measure timestamp deltas,
gaps and index increments from the downloaded CSV before selecting windows.
Source: UCI dataset 791, DOI 10.24432/C5VW3R.

## Adapter behavior

- Streams CSV rows; does not load the 208 MB file into memory.
- Requires the explicit index, timestamp and all 15 sensor columns.
- Requires an explicit timezone in the manifest; there is no implicit default.
  Naive source timestamps are interpreted in that declared zone.
- Rejects non-increasing row IDs, duplicate timestamps, out-of-order rows,
  malformed numeric values and missing columns. Duplicate-timestamp behavior
  must be checked against the official CSV before using this adapter.
- Keeps the dataset's one APU as a single continuous entity/run.
- Leaves observations unverified by default. Set verified=True only after
  verifying archive digest, provenance, license attribution and CSV integrity.

## Leakage-safe protocol

The source adapter deliberately does not make a random split. First apply
chronological boundaries to raw observations, then construct transitions
separately inside each partition. This prevents transitions crossing a split.
For a first benchmark, honor UCI's recommendation: February for training and
later dates for held-out evaluation; a validation window must be specified
inside the later period before the final test window is frozen.

## Limitations

The source is unlabeled except for a small number of separately reported
failure intervals. A next-sensor-state predictor is not itself a validated
failure predictor. The CSV has not yet been downloaded and audited in this
project; row count, cadence, timestamp uniqueness, gaps and value integrity
remain unverified. No real dataset is bundled in Git, and this commit does
not download data or start training.
