# Scientific Data Architecture v1

## Scope

This milestone adds a domain-neutral schema for **structured numeric time-series**.
It does not claim support for arbitrary papers, free-form text, images, genomic
sequences, or multimodal inputs. Those require dedicated encoders and evaluation.

## Data path

1. A source adapter emits `ScientificObservation` records.
2. Each record carries dataset/record identifiers, domain, episode/entity keys,
   timezone-aware timestamp, named numeric features, units, source, license,
   verification state, and an explicit event label.
3. `build_scientific_transitions` filters unverified records by default and
   constructs adjacent transitions within one dataset/domain/entity/episode.
4. Feature order is supplied explicitly. No silent feature coercion occurs.
5. A domain-appropriate scaler must be fitted on training data only; then the
   resulting vectors can be used with `ScientificTransitionModel`.

## Supported initial domains

- Engineering
- Bio Science
- Human Science (public, anonymized, non-personal datasets only)
- Environment

These are schema labels, not evidence that representative datasets have been
ingested or that cross-domain transfer works.

## Safeguards and limitations

- Human-science data must be public and anonymized before ingestion. Do not put
  names, contact details, account identifiers, or sensitive personal records in
  `entity_id` or feature fields.
- Dataset license and source are mandatory metadata; this schema does not itself
  grant permission to use a dataset.
- Episode boundaries are preserved to reduce temporal leakage.
- Units must be consistent within each selected feature and episode.
- Unverified observations are excluded by default.
- This is numeric time-series support, not a general scientific foundation model.
- Existing UELTransitionModel and its tests remain unchanged. The new flexible
  model is a separate experimental path; no candidate is promoted automatically.

## Next gates

1. Add source-specific adapters and dataset manifests after selecting datasets.
2. Add train-only normalization, group/episode-safe train-validation-test splits,
   and dataset fingerprinting for the new schema.
3. Benchmark against persistence and domain-specific baselines.
4. Run small CPU/GPU smoke tests before requesting large-scale compute.
5. Only scale after data licensing, provenance, quality, leakage, hardware, and
   held-out evaluation plans are checked.
