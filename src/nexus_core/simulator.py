"""Synthetic environment for Experiment 001; not a biological model."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


def _clip(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


class Action(str, Enum):
    WATER = "WATER"
    WAIT = "WAIT"
    MORE_LIGHT = "MORE_LIGHT"
    LESS_LIGHT = "LESS_LIGHT"


@dataclass(frozen=True)
class State:
    moisture: float
    light: float
    growth: float

    def __post_init__(self) -> None:
        for name in ("moisture", "light", "growth"):
            value = getattr(self, name)
            if not 0.0 <= value <= 100.0:
                raise ValueError(f"{name} must be between 0 and 100")

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.moisture, self.light, self.growth)


def step(state: State, action: Action) -> State:
    """Apply one deterministic synthetic transition."""
    water = 1.0 if action is Action.WATER else 0.0
    more_light = 1.0 if action is Action.MORE_LIGHT else 0.0
    less_light = 1.0 if action is Action.LESS_LIGHT else 0.0

    moisture = _clip(0.9 * state.moisture + 20.0 * water - 3.0)
    light = _clip(state.light + 12.0 * more_light - 12.0 * less_light)
    growth = _clip(
        state.growth
        + 0.02
        * max(0.0, moisture - 20.0)
        * max(0.0, light - 20.0)
        / 80.0
    )
    return State(moisture=moisture, light=light, growth=growth)
