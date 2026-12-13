# Unified UEL Reasoning Pipeline v1

## Purpose

`UELReasoningPipeline` is an orchestration facade over existing NEXUS-CORE research components. It provides one API while preserving boundaries between prediction, observation, evidence reasoning, review, and candidate training.

This is software integration, not a newly trained general-purpose AI model or proof that UEL is novel or superior.

## Operations

1. **Predict and observe — `run_transition`:** predicts with the active `UELCore`, then records the caller-supplied observed state as a distinct experience. The record enters episodic memory and the EAM review queue.
2. **Review — `next_review`:** inspects the highest-priority queue item. It is consumed only when `consume=True` is explicitly passed.
3. **Contextual reasoning — `reason`:** retrieves temporally active claims from an explicitly supplied `TemporalKnowledgeBase`, groups them by proposed value, and returns context-match and evidence summaries. Competing hypotheses remain visible.
4. **Hypothesis verification — `verify`:** classifies explicit expected/observed value comparisons using caller-supplied review flags and source labels. It does not prove objective truth.
5. **Controlled candidate training — `build_candidate`:** deep-copies the active model, trains on verified training experiences, evaluates on disjoint validation episodes, and returns a decision report. It does not promote or replace the active model.

## Trust boundaries

- The observed outcome is supplied by the caller; this facade does not sense the physical world.
- `verified=True` is caller-provided, not an external audit.
- Contextual evidence scores are heuristics, not calibrated probabilities.
- Hypothesis verification uses explicit value comparisons and caller-provided review flags; it is not natural-language semantic reasoning.
- EAM priority schedules review only; it never directly updates model parameters.
- Candidate training does not automatically read the review queue. Callers curate verified, episode-disjoint datasets.
- No tool execution, device control, network access, autonomous promotion, or self-modification is provided.

## Example

```python
from nexus_core.engine import UELCore
from nexus_core.model import UELTransitionModel
from nexus_core.pipeline import UELReasoningPipeline

core = UELCore(UELTransitionModel())
pipeline = UELReasoningPipeline(core)
step = pipeline.run_transition(
    state=(50, 60, 10), action="WATER",
    observed_state=(62, 60, 10.5), source="synthetic-experiment",
)
review_item = pipeline.next_review()  # inspect; does not remove it
```

## Validation and limitations

Tests cover prediction/observation recording, memory and review integration, explicit queue consumption, contextual evidence retrieval, hypothesis verification, and active-baseline immutability during candidate training.

The synthetic three-dimensional state space remains a narrow research testbed. Generalization to language, images, audio, robotics, or open-world tasks has not been demonstrated.
