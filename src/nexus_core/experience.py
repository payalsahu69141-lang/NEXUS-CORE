"""Typed experience records used by the UEL learning loop."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Sequence

STATE_DIM = 3


def _state(values: Sequence[float], field: str) -> tuple[float, ...]:
    result = tuple(float(v) for v in values)
    if len(result) != STATE_DIM:
        raise ValueError(f"{field} must contain exactly {STATE_DIM} values")
    if any(not math.isfinite(value) or not 0.0 <= value <= 100.0 for value in result):
        raise ValueError(f"{field} values must be between 0 and 100")
    return result


@dataclass(frozen=True)
class Experience:
    """One observed transition; prediction and observation remain distinct."""

    previous_state: tuple[float, ...]
    action: str
    predicted_state: tuple[float, ...]
    observed_state: tuple[float, ...]
    context: tuple[float, ...] = ()
    source: str = "synthetic"
    model_version: str = "0.1.0"
    verified: bool = True
    timestamp: str = ""
    episode_id: str = "default"

    def __post_init__(self) -> None:
        object.__setattr__(self, "previous_state", _state(self.previous_state, "previous_state"))
        object.__setattr__(self, "predicted_state", _state(self.predicted_state, "predicted_state"))
        object.__setattr__(self, "observed_state", _state(self.observed_state, "observed_state"))
        context = tuple(float(v) for v in self.context)
        if any(not math.isfinite(value) for value in context):
            raise ValueError("context values must be finite")
        object.__setattr__(self, "context", context)
        if not self.action:
            raise ValueError("action must be a non-empty string")
        if not self.timestamp:
            object.__setattr__(self, "timestamp", datetime.now(timezone.utc).isoformat())

    @property
    def residual(self) -> tuple[float, ...]:
        return tuple(o - p for p, o in zip(self.predicted_state, self.observed_state))
