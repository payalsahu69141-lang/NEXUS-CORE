# MetroPT-3 Data Quality Review (initial)

## Scope

This review records the structural audit artifact produced by the manual UCI download workflow and the source-metadata discrepancy that must be resolved before scientific training. It is not a scientific validation or dataset-admission approval.

## Audited file identity

- Archive: `metropt3.zip`
- Archive size: 218,381,995 bytes
- Archive SHA-256: `aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a`
- CSV member: `MetroPT3(AirCompressor).csv`
- CSV size: 218,300,507 bytes
- CSV SHA-256: `db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24`

## Structural audit findings

- Observed rows: 1,516,948; matches the UCI page's listed instance count.
- Required timestamp and 15 sensor columns: present.
- Optional `index` column: absent in the audited CSV.
- Rows with missing cells: 0.
- Rows with invalid/non-finite sensor values: 0.
- Duplicate timestamps: 0.
- Out-of-order timestamps: 0.
- Audit result: passed under the configured `Europe/Lisbon` interpretation for naive timestamps.

This structural pass does not establish correct timestamp semantics, sensor calibration, event labels, provenance beyond the downloaded source identity, or scientific suitability.

## Sampling cadence discrepancy

The audit counted 1,516,947 adjacent timestamp intervals:

- 10 seconds: 1,337,521 intervals.
- 9–13 seconds combined: 179,059 intervals.
- 9–13 seconds combined with 10 seconds: 1,516,580 intervals (about 99.976%).
- Greater than 13 seconds: 367 intervals.
- Minimum interval: 8 seconds.
- Maximum interval: 172,918 seconds.

The UCI page itself is inconsistent: its dataset-information section says the data were logged at 1 Hz, while its additional-variable-information section describes 1,516,948 points at 0.1 Hz. The observed CSV cadence is predominantly around 10 seconds, with occasional longer gaps. Do not silently resolve this discrepancy by choosing one metadata statement.

## Timestamp interpretation

The audit workflow interpreted timezone-naive source timestamps using `Europe/Lisbon`. The resulting first and last ISO timestamps therefore reflect that configured assumption. The audit report alone does not prove that the original timestamps are local Lisbon wall-clock time or UTC. Confirm this against the original dataset documentation/data description before treating timestamps as absolute instants or aligning failure reports.

## Training gates

1. Preserve the raw archive and CSV outside Git; pin the SHA-256 values above in the local dataset manifest.
2. Resolve timestamp timezone semantics from source documentation.
3. Keep chronological partitions; UCI recommends the first month for training and the remaining period for testing. Define a separate validation interval without random row splitting.
4. Use gap-aware transition construction. The new `max_gap_seconds` option is deliberately configurable; do not set a production threshold until the nominal cadence and acceptable outage boundary are justified.
5. Review feature units and digital-signal semantics against the source data description.
6. Keep all observations `verified=False` until provenance, timestamp semantics, units, and event interpretation are reviewed.
7. Run a small, reproducible baseline and evaluate on held-out future data before considering any larger training.

## Sources

- UCI MetroPT-3 dataset page: https://archive.ics.uci.edu/dataset/791/metropt%203%20dataset
- Dataset DOI: https://doi.org/10.24432/C5VW3R
- Davari et al. (2021), introductory paper linked from the UCI dataset page.

## Status

Structural audit: passed. Timestamp semantics: unresolved. Scientific admission: pending. Model training: not started.
