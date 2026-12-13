"""Training-only error-prioritized sampling for controlled UEL experiments."""
from __future__ import annotations

import math
from typing import Sequence

from .adaptation_pipeline import CandidateBuildResult, build_candidate
from .experience import Experience
from .model import UELTransitionModel
from .training import compute_example_losses


def compute_error_sampling_weights(
    baseline_model: UELTransitionModel,
    training_experiences: Sequence[Experience],
    *,
    alpha: float = 0.5,
    epsilon: float = 1e-6,
    min_weight: float = 0.1,
    max_weight: float = 10.0,
    device: str = "cpu",
) -> tuple[float, ...]:
    """Convert baseline errors on verified training records into bounded weights.

    Only the supplied training split is read. Weights are relative sampling
    probabilities, not confidence scores or evidence that an example is causal.
    """
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if (
        not math.isfinite(min_weight) or not math.isfinite(max_weight)
        or min_weight <= 0 or max_weight < min_weight
    ):
        raise ValueError("weight bounds must be finite, positive, and ordered")
    losses = compute_example_losses(
        baseline_model, training_experiences, device=device
    )
    raw = [(loss + epsilon) ** alpha for loss in losses]
    if any(not math.isfinite(value) for value in raw):
        raise ValueError("computed sampling weights are not finite")
    mean_raw = sum(raw) / len(raw)
    if not math.isfinite(mean_raw) or mean_raw <= 0:
        raise ValueError("computed sampling weight scale is invalid")
    return tuple(
        min(max(value / mean_raw, min_weight), max_weight) for value in raw
    )


def build_prioritized_candidate(
    baseline_model: UELTransitionModel,
    training_experiences: Sequence[Experience],
    validation_experiences: Sequence[Experience],
    *,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 7,
    alpha: float = 0.5,
    epsilon: float = 1e-6,
    min_weight: float = 0.1,
    max_weight: float = 10.0,
    device: str = "cpu",
    min_verified_examples: int = 20,
    min_relative_improvement: float = 0.01,
) -> CandidateBuildResult:
    """Build an isolated candidate using weights derived only from training data."""
    weights = compute_error_sampling_weights(
        baseline_model, training_experiences, alpha=alpha, epsilon=epsilon,
        min_weight=min_weight, max_weight=max_weight, device=device,
    )
    return build_candidate(
        baseline_model, training_experiences, validation_experiences,
        epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
        seed=seed, device=device, min_verified_examples=min_verified_examples,
        min_relative_improvement=min_relative_improvement,
        sampling_weights=weights,
    )
