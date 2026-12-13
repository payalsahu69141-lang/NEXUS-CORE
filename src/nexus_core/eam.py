"""Experience Alignment Mechanism: review prioritization, not auto-learning."""
from __future__ import annotations

from dataclasses import dataclass

from .experience import Experience


@dataclass(frozen=True)
class ReviewSignals:
    prediction_error: float
    novelty: float
    evidence_conflict: float
    priority: float


def score_experience(
    experience: Experience,
    memory_states: tuple[tuple[float, ...], ...] = (),
    evidence_conflict: float = 0.0,
    error_weight: float = 0.5,
    novelty_weight: float = 0.3,
    conflict_weight: float = 0.2,
) -> ReviewSignals:
    """Score an experience for review; this never changes model parameters."""
    if not 0.0 <= evidence_conflict <= 1.0:
        raise ValueError("evidence_conflict must be between 0 and 1")
    weights = (error_weight, novelty_weight, conflict_weight)
    if any(weight < 0 for weight in weights) or sum(weights) <= 0:
        raise ValueError("weights must be non-negative with a positive sum")

    error = sum(abs(value) for value in experience.residual) / 3.0 / 100.0
    if not memory_states:
        novelty = 1.0
    else:
        distances = []
        for state in memory_states:
            if len(state) != 3:
                raise ValueError("memory states must have exactly 3 values")
            distance = sum(abs(a - b) for a, b in zip(experience.previous_state, state)) / 3.0 / 100.0
            distances.append(distance)
        novelty = min(1.0, min(distances))

    total = sum(weights)
    priority = (
        error_weight * error
        + novelty_weight * novelty
        + conflict_weight * evidence_conflict
    ) / total
    return ReviewSignals(error, novelty, evidence_conflict, priority)
