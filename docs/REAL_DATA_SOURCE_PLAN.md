# Real Data Source Plan v1

This is a candidate register, not a claim that any source has been downloaded,
accepted into the training corpus, or used to train a model.

## Initial shared-foundation sources

| Domain | Candidate | Data characteristics | Rights / access notes | Readiness |
|---|---|---|---|---|
| Engineering | UCI MetroPT-3, DOI 10.24432/C5VW3R | Operational metro compressor sensor time series; 1,516,948 observations and 15 features | UCI source page states CC BY 4.0; cite Davari et al. and UCI. | Candidate selected for first real-data adapter; checksum and file audit still required. |
| Bio Science | PLOS Figshare, “Circadian characteristics of module eigengenes”, DOI 10.1371/journal.pbio.3001802.s033 | Arabidopsis gene-expression TPM data across a 24–68 hour time window | Dataset catalog records CC BY 4.0; preserve article and dataset attribution. | Candidate; inspect workbook schema, sample/replicate design, and timepoint semantics before mapping. |
| Human Science | World Bank World Development Indicators (WDI) API | Country-level aggregate indicators, annual and other supported frequencies | Free access under World Bank Dataset Terms; attribution required. Some indicators may have third-party terms, so check each indicator's metadata. | Candidate; use only aggregate country-level indicators, no person-level records. |

## Source references

- MetroPT-3: https://archive.ics.uci.edu/dataset/791/metropt%203%20dataset
- MetroPT-3 DOI: https://doi.org/10.24432/C5VW3R
- Arabidopsis circadian module-eigengene data:
  https://plos.figshare.com/articles/dataset/Circadian_characteristics_of_module_eigengenes_/21326451
- World Bank WDI API documentation:
  https://datahelpdesk.worldbank.org/knowledgebase/articles/889392
- World Bank dataset terms:
  https://www.worldbank.org/ext/en/legal/terms-conditions/datasets

## Ingestion order and gates

1. **Engineering first:** MetroPT-3 is a real operational sensor series and fits the current numeric time-series schema. The series represents one compressor, so do not randomly split adjacent rows. Implement chronological train/validation/test boundaries, gap and duplicate checks, sensor-unit audit, and a pinned SHA-256 before training.
2. **Bio Science second:** parse the Arabidopsis workbook only after identifying its sample, replicate, gene/module and timepoint columns. Do not treat gene identifiers as numeric magnitudes. Choose a biologically valid grouping and avoid mixing replicates across partitions.
3. **Human Science third:** query selected WDI indicators at country level. Preserve indicator metadata, source notes, units, year and country. Split by time or held-out countries as appropriate; do not create synthetic person identifiers.

## Non-negotiable admission checks

- Store raw datasets outside Git; keep only manifests, attribution, checksums, and preprocessing code in the repository.
- Verify the exact downloaded file, SHA-256, archive members, row count, schema, units, missingness, duplicates, time coverage, and provenance.
- Review the actual source terms and any indicator-level or third-party restrictions before ingestion.
- Keep training, validation and test partitions independent under a domain-appropriate temporal or group split. Fit normalization only on training data.
- Keep sensitive or identifiable human records out of this project. Human Science means public aggregate, non-personal data only.
- Start with a reproducible baseline and modest compute. Large-scale training is a later gate, not implied by dataset availability.

## Current status

The repository has a generic CSV manifest adapter and generic episode-group split.
It does **not yet** have source-specific MetroPT-3, Arabidopsis workbook, or WDI
API adapters. The MetroPT-3 chronological split is a prerequisite before that
dataset can be safely used for evaluation. No real-data training has started.
