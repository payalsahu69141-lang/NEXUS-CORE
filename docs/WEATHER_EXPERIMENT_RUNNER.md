# Weather Experiment Runner

The weather experiment runner builds a chronological dataset and evaluates an
untrained temperature-persistence baseline on its held-out test partition.

Before dataset construction it now uses the verified dataset gate:
- every record's normalized SHA-256 content digest must match;
- human review events are ordered by timezone-aware `reviewed_at`;
- conflicting decisions at the same timestamp are rejected;
- pending and rejected evidence is excluded by the dataset builder.

The report includes verified and mismatched digest counts. A matching digest
does not authenticate the source or prove the observation is true.

This workflow evaluates a simple persistence baseline. It does not train
NEXUS-CORE weights, fetch data, or promote a model.
