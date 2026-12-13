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
- training_orchestrator.py — end-to-end episode-safe run orchestration, validation-gated candidate evaluation, held-out test reporting, and dataset fingerprinting.

- experiment_comparison.py — descriptive comparison of registry records with identical dataset fingerprints and episode splits; no automatic model selection or promotion.
- adaptation_pipeline.py — isolated candidate training and validation; baseline is preserved.
- robustness.py — aggregate and per-action held-out regression gate.
- multi_seed.py — repeated-seed candidate evaluation with no automatic selection or promotion.
- knowledge.py and causal.py — evidence-linked claims and matched intervention estimates.
- error_analysis.py — descriptive residual metrics overall, by action, and by state dimension.
- history_task.py and memory_generalization.py — synthetic within-episode history task and memory/no-memory ablation.
- sequential_task.py and retention.py — sequential learning and rehearsal/replay retention comparison.
- consolidation.py — provenance-preserving pattern candidates from repeated verified experiences.
- sequence_model.py and sequence_training.py — GRU-based ordered-history predictor and training/evaluation.
- ordered_history_task.py and ordered_history_experiment.py — synthetic order-sensitive comparison against mean-memory baseline.
- ordered_history_multiseed.py — paired recurrent-vs-mean-memory evaluation across multiple seeds.\n- sequence_generalization_task.py and sequence_generalization_experiment.py — short-delay training versus held-out longer-delay sequence evaluation.\n- sequence_generalization_multiseed.py — paired repeated-seed evaluation for the delayed-sequence task.
- simulator.py — deterministic synthetic environment for controlled experiments.
- experiment.py — reproducible episode splits and A/B/C/D model ablations.

## Research safeguards

EAM review does not automatically modify model parameters. Candidate updates are trained separately and evaluated before any human-approved promotion. Synthetic experiments are diagnostic only and do not establish general intelligence. Future real-world tools must use least privilege, explicit permission, audit logs, and human confirmation for consequential actions.

## First experiment

Experiment 001 uses a synthetic plant-like environment with soil moisture, light, and an abstract growth score. It is a controlled software testbed, not a scientifically accurate biological model.

## Repository map

- docs/ARCHITECTURE.md — system architecture.
- docs/EAM_DESIGN.md — experience records and review signals.
- docs/RESEARCH_ROADMAP.md — hypotheses, baselines, and metrics.
- docs/ORDERED_HISTORY_EXPERIMENT.md — recurrent ordered-history task and limitations.
- docs/ORDERED_HISTORY_MULTI_SEED.md — paired repeated-seed protocol and limitations.\n- docs/SEQUENCE_GENERALIZATION.md — delayed-sequence generalization protocol and limitations.\n- docs/SEQUENCE_GENERALIZATION_MULTI_SEED.md — repeated-seed protocol and interpretation limits.
- src/nexus_core/ — research implementation.
- tests/ — unit and research-pipeline tests.

## Quick start

Python 3.11 or newer:

```bash
python -m pip install -e ".[training,dev]"
pytest
```

## Current scope

This is an early research implementation, not a validated new learning paradigm. The model has not been trained on a substantial real-world dataset or benchmarked against established large-scale baselines. It does not provide general intelligence or production autonomy.
\n\n## Mobile Test App\n\nA responsive FastAPI test console is available at `src/nexus_core/web_app.py`. See [docs/MOBILE_TEST_APP.md](docs/MOBILE_TEST_APP.md) for setup and test instructions. Install with `pip install -e ".[app,training]"` and run `uvicorn nexus_core.web_app:app --host 0.0.0.0 --port 8000`.\n

## Multi-Task Sequence Benchmark v1

Compare the mean-memory baseline and GRU ordered-history model across delayed-order and variable-token synthetic sequence families. Each model is trained independently per family; this is a multi-task robustness benchmark, not cross-task weight transfer. See [benchmark protocol](docs/MULTI_TASK_SEQUENCE_BENCHMARK.md) and run it with `nexus-core-multi-task-benchmark` once the CLI entry point is added, or call `run_multi_task_benchmark()` from Python.
