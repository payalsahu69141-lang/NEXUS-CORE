# MetroPT-3 Download and Ingestion

The official UCI MetroPT-3 dataset contains 1,516,948 observations and 15
sensor features. UCI lists the dataset under CC BY 4.0; cite the creators and
DOI (10.24432/C5VW3R) when using it. The source page contains conflicting
sampling-rate descriptions, so cadence must be measured from the downloaded
timestamps rather than assumed.

## Download

Run locally from the repository root:

```bash
python scripts/download_metropt3.py
```

The script streams the official UCI ZIP to `data/raw/metropt3/`, validates
that it is a ZIP, extracts exactly one expected CSV member, and reports
archive and CSV SHA-256 digests. Raw data stays outside Git. An optional
`--expected-sha256` is accepted only when the digest comes from an
independently trusted record.

A successful download is **not** the same as verified data. The script
always reports `verified: false`; a maintainer must independently check
provenance, license attribution, archive digest, CSV structure, timestamp
ordering, missingness, units, cadence and failure-event semantics before
approving any records.

## Audit

After download, run:

```bash
python scripts/audit_metropt3.py \
  --archive data/raw/metropt3/metropt3.zip \
  --csv "data/raw/metropt3/MetroPT3(AirCompressor).csv" \
  --timezone Europe/Lisbon
```

The audit is a structural gate, not model training. For this single continuous
compressor stream, use chronological windows and build transitions separately
inside each split. Do not use a random episode split. No real-data training
starts until the data review and split approval are complete.

## Attribution

Davari, N., Veloso, B., Ribeiro, R., & Gama, J. (2021). *MetroPT-3 Dataset*.
UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R.
License: Creative Commons Attribution 4.0 International.
