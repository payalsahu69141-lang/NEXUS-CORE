"""Held-out open-loop evaluation for bounded UEL world-model rollouts."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .experience import Experience
from .world_model import UELWorldModel


@dataclass(frozen=True)
class HorizonMetrics:
    """Prediction error aggregated at one rollout horizon."""

    horizon: int
    examples: int
    state_mse: float
    state_mae: float


@dataclass(frozen=True)
class WorldModelEvaluationReport:
    """Descriptive held-out rollout metrics; not a causal or truth guarantee."""

    episode_count: int
    prediction_count: int
    max_evaluated_horizon: int
    horizon_metrics: tuple[HorizonMetrics, ...]


def evaluate_world_model_rollouts(
    world_model: UELWorldModel,
    episodes: Sequence[Sequence[Experience]],
    *,
    max_horizon: int | None = None,
) -> WorldModelEvaluationReport:
    """Evaluate open-loop predictions against observed states in held-out episodes.

    Each episode must be ordered, verified, contiguous, and use a constant
    context because the current rollout API holds context fixed. Predictions
    are generated without feeding observed states back into the rollout.
    The caller is responsible for keeping these episodes out of training and
    model-selection data.
    """
    if not episodes:
        raise ValueError("at least one held-out episode is required")
    horizon_limit = world_model.max_horizon if max_horizon is None else max_horizon
    if not isinstance(horizon_limit, int) or isinstance(horizon_limit, bool) or horizon_limit < 1:
        raise ValueError("max_horizon must be a positive integer")
    horizon_limit = min(horizon_limit, world_model.max_horizon)

    seen_episode_ids: set[str] = set()
    errors: dict[int, list[float]] = {}
    absolute_errors: dict[int, list[float]] = {}
    prediction_count = 0

    for episode in episodes:
        records = tuple(episode)
        if not records:
            raise ValueError("held-out episodes cannot be empty")
        if any(not isinstance(item, Experience) for item in records):
            raise TypeError("episodes must contain Experience records")
        episode_id = records[0].episode_id
        if not episode_id or any(item.episode_id != episode_id for item in records):
            raise ValueError("each sequence must contain exactly one episode_id")
        if episode_id in seen_episode_ids:
            raise ValueError("episode_id values must be unique across input episodes")
        seen_episode_ids.add(episode_id)
        if any(not item.verified for item in records):
            raise ValueError("world-model evaluation accepts verified records only")
        if any(item.context != records[0].context for item in records):
            raise ValueError("context must remain constant within an evaluated episode")
        for previous, current in zip(records, records[1:]):
            if previous.observed_state != current.previous_state:
                raise ValueError("episode transitions must be contiguous and ordered")

        selected = records[:horizon_limit]
        rollout = world_model.rollout(
            selected[0].previous_state,
            tuple(item.action for item in selected),
            selected[0].context,
        )
        for horizon, (prediction, observed) in enumerate(zip(rollout.steps, selected), start=1):
            squared = [(pred - actual) ** 2
                       for pred, actual in zip(prediction.predicted_state, observed.observed_state)]
            absolute = [abs(pred - actual)
                        for pred, actual in zip(prediction.predicted_state, observed.observed_state)]
            if not all(math.isfinite(value) for value in squared + absolute):
                raise ValueError("world model produced non-finite prediction errors")
            errors.setdefault(horizon, []).extend(squared)
            absolute_errors.setdefault(horizon, []).extend(absolute)
            prediction_count += 1

    metrics = tuple(
        HorizonMetrics(
            horizon=horizon,
            examples=len(errors[horizon]) // 3,
            state_mse=sum(errors[horizon]) / len(errors[horizon]),
            state_mae=sum(absolute_errors[horizon]) / len(absolute_errors[horizon]),
        )
        for horizon in sorted(errors)
    )
    return WorldModelEvaluationReport(
        episode_count=len(seen_episode_ids),
        prediction_count=prediction_count,
        max_evaluated_horizon=max(metrics[-1].horizon, 0),
        horizon_metrics=metrics,
    )
