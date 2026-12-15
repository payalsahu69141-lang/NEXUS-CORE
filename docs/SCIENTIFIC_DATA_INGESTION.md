# Scientific Data Ingestion v1

## CSV adapter

`CsvDatasetManifest` explicitly maps CSV columns to dataset metadata and named
numeric features. Source and license identifiers are required. No column
auto-detection or feature-order inference occurs. Unknown columns are ignored.
Duplicate record IDs, missing mapped columns, and invalid numeric values fail
closed with row context.

The adapter is a parser, not a license checker. Dataset terms must be reviewed
before data is used. For human-science data, only public, anonymized,
non-personal datasets are in scope; direct identifiers and sensitive records
must not be imported.

## Leakage-aware preparation

`split_scientific_transitions` assigns complete dataset/entity/episode groups
to train, validation, or test. The scaler is fitted only on caller-supplied
training states and then reused unchanged on validation/test states.

## Current boundary

This milestone supports CSV-based structured numeric observations only.
It does not fetch data from the internet, verify source truth, perform semantic
text extraction, or launch model training. A source-specific manifest and
dataset review are still required before any real dataset can be admitted.
