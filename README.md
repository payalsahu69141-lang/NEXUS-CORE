# NEXUS-CORE

**Research direction:** Unified Experience Learning (UEL)

NEXUS-CORE explores a testable architecture for agents that learn from structured experience: represent a situation, predict how an event changes it, compare prediction with observation, preserve evidence in memory, and evaluate candidate updates.

> **Research status:** UEL and the Experience Alignment Mechanism (EAM) are hypotheses to test—not established breakthroughs, proven general intelligence, or claims of being first in the world.

## Research question

Can coordinated state representation, event-conditioned prediction, evidence-linked memory, and prediction-error-guided review improve generalization to unseen conditions compared with simpler baselines?

## Implemented research components

- experience.py — typed transition records; predictions and observations remain distinct.
- model.py — PyTorch event-conditioned state-transition predictor.
- memory.py — bounded episodic memory with deterministic retrieval and summary.
- eam.py — prediction-error, novelty, and explicit evidence-conflict review signals.
- engine.py — integrated predict → observe → record → review loop.
- world_model.py — bounded multi-step rollouts and hypothetical scenario comparisons.
- review_queue.py — bounded EAM priority queue for experiences awaiting review.
- training.py — training and held-out evaluation helpers with prior-episode memory summaries.
- adaptation_pipeline.py — isolated candidate training and validation; baseline is preserved.
- robustness.py — aggregate and per-action held-out regression gate.
- multi_seed.py — repeated-seed candidate evaluation with no automatic selection or promotion.
- knowledge.py and causal.py — evidence-linked claims and matched intervention estimates.
- error_analysis.py — descriptive residual metrics overall, by action, and by state dimension.
- history_task.py and memory_generalization.py — synthetic within-episode history task and memory/no-memory ablation.
- sequential_task.py and retention.py — sequential task benchmark and rehearsal/replay retention comparison.
- consolidation.py — provenance-preserving pattern candidates from repeated verified experiences.
- simulator.py — deterministic synthetic environment for controlled experiments.
- experiment.py — reproducible episode splits and A/B/C/D model ablations.

The current engine records and scores experiences, then places review candidates in a bounded priority queue. **EAM review does not automatically modify model parameters.** Candidate updates are trained separately, then evaluated through validation and held-out robustness gates. Multi-seed evaluation reports consistency but never promotes a candidate. World Model rollouts are hypothetical predictions; errors may compound over longer horizons.

## First experiment

Experiment 001 uses a synthetic plant-like environment with soil moisture, light, and an abstract growth score. It is a controlled software testbed, **not a scientifically accurate biological model**.

## Repository map

- docs/ARCHITECTURE.md — system architecture and boundaries.
- docs/EAM_DESIGN.md — experience records and review signals.
- docs/RESEARCH_ROADMAP.md — hypotheses, baselines, and metrics.
- docs/WORLD_MODEL.md — predictive rollouts and scenario-comparison limits.
- docs/REVIEW_QUEUE.md — EAM review queue and capacity behavior.
- docs/CONTROLLED_ADAPTATION_PIPELINE.md — isolated candidate training.
- docs/ROBUSTNESS_GATE.md — held-out aggregate and per-action checks.
- docs/MULTI_SEED_EVALUATION.md — repeated-seed evaluation and limitations.
- docs/PREDICTION_ERROR_ANALYSIS.md — residual metrics and interpretation limits.
- docs/MEMORY_GENERALIZATION.md — within-episode memory experiment and limitations.
- docs/SEQUENTIAL_RETENTION.md — sequential learning, forgetting metrics and replay baseline.
- docs/MEMORY_CONSOLIDATION.md — evidence thresholds, confidence limits and provenance rules.
- src/nexus_core/ — research implementation.
- tests/ — unit and research-pipeline tests.

## Principles

1. Separate observations, simulator ground truth, learned representations, and memory.
2. Test causal claims with controlled interventions, not passive correlation alone.
3. Preserve provenance, confidence, contradictions, and version history.
4. Compare against simple baselines on held-out conditions.
5. Evaluate candidate updates in isolation and preserve rollback.
6. Future real-world tools must use least privilege, explicit permission, audit logs, and human confirmation for consequential actions.

## Quick start

Python 3.11 or newer:

```bash
python -m pip install -e ".[training,dev]"
pytest
```

Run the first ablation experiment with:

```bash
python -m nexus_core.run_experiment
```

PyTorch is an optional training dependency and is not required to import the simulator, experience records, memory, or EAM scoring modules.

## Current scope

This is an early research implementation, not a validated new learning paradigm. The model has not yet been trained on a substantial real-world dataset or benchmarked against established baselines. It does not provide general intelligence, production autonomy, or uncontrolled device/computer control.

### Adaptive prediction research

- `src/nexus_core/adaptive_sampling.py`: computes bounded error-prioritized sampling weights from verified training experiences only and builds an isolated candidate.
- `src/nexus_core/training.py`: exposes per-example losses and optional weighted sampling; uniform sampling remains the default.
- `tests/test_adaptive_sampling.py`: checks weighting, verification, split isolation, and baseline immutability.
- `docs/ADAPTIVE_PREDICTION_RESEARCH.md`: records the experiment protocol and limitations.

### Adaptive learning evaluation

- `src/nexus_core/adaptive_evaluation.py`: paired-seed comparison of uniform and error-prioritized candidate training using identical episode splits.
- `tests/test_adaptive_evaluation.py`: checks paired reports, split leakage rejection, and baseline immutability.
- `docs/ADAPTIVE_LEARNING_EVALUATION.md`: documents the evaluation protocol and holdout limitations.
\n\n### UEL Memory Generalization v1\n\n- `src/nexus_core/history_task.py`: generates an episode-disjoint synthetic task where later outcomes depend on an earlier observation.\n- `src/nexus_core/memory_generalization.py`: compares memory-disabled and memory-enabled predictors on the same train/validation/test splits.\n- `tests/test_history_task.py` and `tests/test_memory_generalization.py`: check determinism, split isolation, episode ordering and metric reporting.\n- This milestone tests short within-episode history, not long-term cross-session memory or catastrophic forgetting. A positive result is limited to the constructed task.\n

### Sequential Learning & Retention v1

- `src/nexus_core/sequential_task.py`: creates two synthetic tasks with separated input domains and episode-disjoint train/test data.
- `src/nexus_core/retention.py`: compares Task A → Task B fine-tuning with a Task A rehearsal/replay baseline.
- `tests/test_sequential_task.py` and `tests/test_retention.py`: validate deterministic data, split isolation and metric reporting.
- Episodic summary input is disabled in this benchmark to isolate parameter retention. This is a small synthetic diagnostic, not a full continual-learning benchmark.


### Memory Consolidation v1

- `src/nexus_core/consolidation.py` groups verified experiences by action and discretized prior-state bucket, then calculates mean residuals, dispersion, support and source provenance.
- `tests/test_consolidation.py` covers verification filtering, support thresholds, grouping and invalid settings.
- Consolidation produces reviewable candidates only; it does not auto-promote claims, delete episodes, or change model parameters. Its confidence score is a heuristic, not a calibrated probability.


### Contradiction Resolution v1

- `src/nexus_core/contradiction.py` groups incompatible claims and classifies verification/confidence disagreements for review.
- `tests/test_contradiction.py` covers competing verified claims, verification mismatch, confidence gaps and non-conflicts.
- The resolver never chooses a winner, changes claim status, removes evidence, or modifies model weights. See `docs/CONTRADICTION_RESOLUTION.md`.


### Source Reliability Engine v1

- `src/nexus_core/source_reliability.py` summarizes independently reviewed evidence outcomes using a Beta(1,1)-smoothed posterior mean and Wilson interval.
- `tests/test_source_reliability.py` checks unreviewed exclusion, uncertainty, duplicate evidence rejection and source self-review rejection.
- Scores are descriptive only; they are not automatically applied to claim confidence, source ranking, filtering or model training. See `docs/SOURCE_RELIABILITY.md`.


### Temporal Knowledge Engine v1

- `src/nexus_core/temporal_knowledge.py` stores immutable claims with separate recorded-at and valid-time fields, explicit supersession links, historical queries and point-in-time active views.
- `tests/test_temporal_knowledge.py` covers validity windows, future-effective supersession, history preservation, duplicate IDs and timezone validation.
- Supersession never deletes history or independently proves truth. See `docs/TEMPORAL_KNOWLEDGE.md`.


### Contextual Reasoning Engine v1

- `src/nexus_core/contextual_reasoning.py` groups temporally active evidence into context-aware candidate hypotheses and exposes transparent heuristic scores.
- `tests/test_contextual_reasoning.py` covers context matching, conflicting hypotheses, unverified evidence, supersession and invalid metadata.
- The engine does not declare truth or automatically choose a winner. See `docs/CONTEXTUAL_REASONING.md`.


### NEXUS Visual Engine (NVE) v1

- `src/nexus_core/visualization.py` defines validated, renderer-independent visual explanations: diagrams, charts, timelines, and a preliminary 3D scene descriptor.
- Narration steps can highlight and focus visual elements for synchronized voice explanations.
- `tests/test_visualization.py` checks serialization, references, bounds, and invalid payloads.
- `docs/NEXUS_VISUAL_ENGINE.md` documents the contract and its limits.
- This milestone defines data only; it does not yet render a UI, generate holograms, capture device screens, or execute device actions.
