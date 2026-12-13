"""Bounded episodic memory for the first UEL implementation."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable

from .experience import Experience, STATE_DIM


@dataclass(frozen=True)
class MemorySummary:
    state_mean: tuple[float, ...]
    retrieved_count: int


class EpisodicMemory:
    """A deterministic recent-experience buffer, not a learned memory model."""

    def __init__(self, capacity: int = 256) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._records: deque[Experience] = deque(maxlen=capacity)

    def add(self, experience: Experience) -> None:
        self._records.append(experience)

    def extend(self, experiences: Iterable[Experience]) -> None:
        for experience in experiences:
            self.add(experience)

    def retrieve_recent(self, limit: int = 5) -> tuple[Experience, ...]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        return tuple(list(self._records)[-limit:])

    def summarize(self, limit: int = 5) -> MemorySummary:
        records = tuple(record for record in self.retrieve_recent(limit) if record.verified)
        if not records:
            return MemorySummary((0.0,) * STATE_DIM, 0)
        means = tuple(
            sum(record.observed_state[i] for record in records) / len(records)
            for i in range(STATE_DIM)
        )
        return MemorySummary(means, len(records))

    def __len__(self) -> int:
        return len(self._records)
