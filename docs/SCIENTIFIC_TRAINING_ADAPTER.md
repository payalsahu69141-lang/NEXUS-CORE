# Scientific transition training adapter

This adapter connects `ScientificTransition` records to the existing
`ScientificTransitionModel`. It trains a numeric next-state predictor; it is
not a language model, multimodal model, or Jarvis assistant.

## Safety and data boundaries

- Supply three chronological partitions created independently. Build transitions
  inside each partition, never across train/validation/test boundaries.
- Fit normalization on training previous/next states only.
- Select the candidate using validation loss; evaluate the held-out test set once.
- Compare against a persistence baseline (predict the next state equals the
  previous state).
- The function returns an isolated candidate and metrics. It does not promote,
  deploy, or alter production weights.
- Keep MetroPT-3 `verified=False` until timezone interpretation, source
  provenance, feature units/semantics, and data quality are independently
  reviewed. The adapter does not change verification status.

## Usage

Install optional training dependencies:

```bash
pip install -e '.[training]'
```

Then call `train_scientific_transition_model(train, validation, test)` with
non-empty `ScientificTransition` sequences. The action vocabulary is derived
from training only; unseen validation/test actions are rejected.

## Current limitation

This is a batch API and expects transition partitions in memory. It is not yet
the streaming 1.5-million-row MetroPT-3 CSV-to-training command. That requires
a separate bounded-memory chronological partition/window pipeline and an
explicitly reviewed timestamp interpretation. No MetroPT-3 training is run by
adding this module.
