"""Bounded predictive rollouts and counterfactual comparisons for UEL."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .engine import Prediction, UELCore
from .experience import STATE_DIM


@dataclass(frozen=True)
class Rollout:
    """A model-generated trajectory; states after step zero are predictions."""

    initial_state: tuple[float, ...]
    steps: tuple[Prediction, ...]

    @property
    def final_state(self) -> tuple[float, ...]:
        return self.steps[-1].predicted_state if self.steps else self.initial_state


@dataclass(frozen=True)
class ScenarioRollout:
    """One named hypothetical action sequence from a shared initial condition."""

    name: str
    rollout: Rollout


class UELWorldModel:
    """Expose bounded multi-step prediction through the existing UELCore.

    This class does not train or update the model. Multi-step predictions feed
    each predicted state into the next step, so errors may compound.
    """

    def __init__(self, core: UELCore, *, max_horizon: int = 20) -> None:
        if max_horizon < 1:
            raise ValueError("max_horizon must be at least 1")
        self.core = core
        self.max_horizon = max_horizon

    def rollout(
        self,
        initial_state: Sequence[float],
        actions: Sequence[str],
        context: Sequence[float] = (),
    ) -> Rollout:
        state = tuple(float(value) for value in initial_state)
        if len(state) != STATE_DIM or any(not 0.0 <= value <= 100.0 for value in state):
            raise ValueError(f"initial_state must contain {STATE_DIM} values in [0, 100]")
        if len(actions) > self.max_horizon:
            raise ValueError(f"rollout exceeds max_horizon={self.max_horizon}")

        predictions: list[Prediction] = []
        for action in actions:
            prediction = self.core.predict(state, action, context)
            predictions.append(prediction)
            state = prediction.predicted_state
        return Rollout(tuple(float(value) for value in initial_state), tuple(predictions))

    def compare_scenarios(
        self,
        initial_state: Sequence[float],
        scenarios: Mapping[str, Sequence[str]],
        context: Sequence[float] = (),
    ) -> tuple[ScenarioRollout, ...]:
        """Compare hypothetical sequences from the same state and context.

        These are model-generated counterfactual predictions, not observed
        outcomes and not causal proof. At least two named scenarios are needed.
        """
        if len(scenarios) < 2:
            raise ValueError("at least two scenarios are required")
        results = []
        for name, actions in scenarios.items():
            if not name.strip():
                raise ValueError("scenario names must be non-empty")
            results.append(
                ScenarioRollout(
                    name=name,
                    rollout=self.rollout(initial_state, actions, context),
                )
            )
        return tuple(results)
