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

## Uploaded Data Description PDF review

The user-provided `Data Description_Metro.pdf` (3 pages) was reviewed on 2026-12-16.

- Page 1's dataset-characteristics table reports 15,169,480 instances and 15 attributes.
- Pages 1 and 2 describe the data as logged/collected at 1 Hz from February to August 2020.
- The PDF describes 15 sensor features: seven analogue signals (TP2, TP3, H1, DV pressure, Reservoirs, Motor Current, Oil Temperature) and eight digital signals (COMP, DV electric, TOWERS, MPG, LPS, Pressure Switch, Oil Level, Caudal Impulse).
- The PDF provides engineering meanings and some units for these signals; the digital signals are described as operating/control/status signals, not continuous analogue measurements.
- Page 3 says the dataset is unlabeled and lists four company air-leak failure-report intervals:
  - 2020-04-18 00:00 to 2020-04-18 23:59.
  - 2020-05-29 23:30 to 2020-05-30 06:00.
  - 2020-06-05 10:00 to 2020-06-07 14:30.
  - 2020-07-15 14:30 to 2020-07-15 19:00.
- The failure-report table marks these as high-stress air-leak events. It also includes maintenance notes; these notes must be preserved as source text and not reinterpreted as event labels.
- The PDF does not specify the timezone for its failure-report timestamps or establish whether the CSV timestamps are UTC or local wall-clock time.

### Unresolved count and cadence conflict

The PDF's stated instance count (15,169,480) is ten times the audited CSV row count (1,516,948). The PDF's stated 1 Hz cadence also conflicts with the audited CSV's predominantly 10-second timestamp intervals. The UCI webpage contains a separate 1 Hz versus 0.1 Hz metadata inconsistency. These are documented source disagreements, not grounds to alter the CSV, synthesize rows, or infer a correction.

Before training, verify whether the PDF metadata refers to another export/version, whether the audited CSV is the intended dataset file, and what the authoritative sampling cadence is. Do not manufacture an explanation or scale the data to force a match.

## Timestamp interpretation

The audit workflow interpreted timezone-naive source timestamps using `Europe/Lisbon`. The resulting first and last ISO timestamps therefore reflect that configured assumption. The audit report alone does not prove that the original timestamps are local Lisbon wall-clock time or UTC. The PDF's failure reports also omit timezone information. Confirm both timestamp conventions against authoritative source documentation before treating timestamps as absolute instants or aligning failure reports.

## Training gates

1. Preserve the raw archive and CSV outside Git; pin the SHA-256 values above in the local dataset manifest.
2. Resolve the PDF-versus-CSV instance-count discrepancy and confirm the intended source file/version.
3. Resolve timestamp timezone semantics for both sensor data and failure reports.
4. Confirm the authoritative sampling cadence; do not assume 1 Hz or 0.1 Hz solely from conflicting metadata.
5. Keep chronological partitions; UCI recommends the first month for training and the remaining period for testing. Define a separate validation interval without random row splitting.
6. Use gap-aware transition construction. The new `max_gap_seconds` option is deliberately configurable; do not set a production threshold until the nominal cadence and acceptable outage boundary are justified.
7. Review feature units and digital-signal semantics against the source data description.
8. Treat the four company failure-report intervals as candidate event annotations only after timezone and alignment review; the dataset remains described as unlabeled.
9. Keep all observations `verified=False` until provenance, source-version identity, timestamp semantics, units, and event interpretation are reviewed.
10. Run a small, reproducible baseline and evaluate on held-out future data before considering any larger training.

## Sources

- UCI MetroPT-3 dataset page: https://archive.ics.uci.edu/dataset/791/metropt%203%20dataset
- Dataset DOI: https://doi.org/10.24432/C5VW3R
- User-provided `Data Description_Metro.pdf` (3 pages; reviewed 2026-12-16).
- Davari et al. (2021), introductory paper linked from the UCI dataset page.
- Veloso et al. (2022), *The MetroPT dataset for predictive maintenance*, Scientific Data 9, 764, DOI: 10.1038/s41597-022-01877-3.

## Status

Structural audit: passed. PDF reviewed. Instance-count discrepancy: unresolved. Sampling cadence: unresolved. Timestamp semantics: unresolved. Scientific admission: pending. Model training: not started.
