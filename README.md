# NEXUS-CORE

**Research direction:** Unified Experience Learning (UEL)

NEXUS-CORE explores a testable architecture for agents that learn from structured experience: represent a situation, predict how an event changes it, compare prediction with observation, preserve evidence in memory, and evaluate candidate updates.

> **Research status:** UEL and the Experience Alignment Mechanism (EAM) are hypotheses to test—not established breakthroughs, proven general intelligence, or claims of being first in the world.

## Research question

Can coordinated state representation, event-conditioned prediction, evidence-linked memory, and prediction-error-guided review improve generalization to unseen conditions compared with simpler baselines?

## First experiment

Experiment 001 uses a synthetic plant-like environment with soil moisture, light, and an abstract growth score. It is a controlled software testbed, **not a scientifically accurate biological model**.

## Repository map

- `docs/ARCHITECTURE.md` — system architecture and boundaries.
- `docs/EAM_DESIGN.md` — experience records and review signals.
- `docs/RESEARCH_ROADMAP.md` — hypotheses, baselines, and metrics.
- `src/nexus_core/simulator.py` — deterministic toy environment.
- `tests/` — simulator tests.

## Principles

1. Separate observations, simulator ground truth, learned representations, and memory.
2. Test causal claims with controlled interventions, not passive correlation alone.
3. Preserve provenance, confidence, contradictions, and version history.
4. Compare against simple baselines on held-out conditions.
5. Evaluate candidate updates in a sandbox and preserve rollback.
6. Future real-world tools must use least privilege, explicit permission, audit logs, and human confirmation for consequential actions.

## Quick start

Python 3.11 or newer:

```bash
python -m pip install -e ".[dev]"
pytest
```

## Current scope

This is an initial research scaffold. It does not yet contain a trained model, validated learning mechanism, production agent, or autonomous device/computer control.
