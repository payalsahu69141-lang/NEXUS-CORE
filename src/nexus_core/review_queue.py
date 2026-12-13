"""Bounded priority queue for EAM experience review; never trains models."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .eam import ReviewSignals
from .experience import Experience


@dataclass(frozen=True)
class ReviewEntry:
    experience: Experience
    signals: ReviewSignals
    sequence: int


class EAMReviewQueue:
    """Keep the highest-priority review items with FIFO tie-breaking.

    When full, a new item replaces the lowest-priority item only if its
    priority is strictly higher. Queue operations do not modify model weights.
    """

    def __init__(self, capacity: int = 256) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._entries: list[ReviewEntry] = []
        self._next_sequence = 0

    @staticmethod
    def _validate(signals: ReviewSignals) -> None:
        values = (
            signals.prediction_error,
            signals.novelty,
            signals.evidence_conflict,
            signals.priority,
        )
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            raise ValueError("review signals must be finite values in [0, 1]")

    def add(self, experience: Experience, signals: ReviewSignals) -> bool:
        """Add an item; return False when a full queue rejects it."""
        self._validate(signals)
        entry = ReviewEntry(experience, signals, self._next_sequence)
        self._next_sequence += 1
        if len(self._entries) < self.capacity:
            self._entries.append(entry)
            return True

        lowest = min(
            self._entries,
            key=lambda item: (item.signals.priority, -item.sequence),
        )
        if signals.priority <= lowest.signals.priority:
            return False
        self._entries.remove(lowest)
        self._entries.append(entry)
        return True

    def peek_next(self) -> ReviewEntry | None:
        """Return highest priority; older entries win ties."""
        if not self._entries:
            return None
        return max(
            self._entries,
            key=lambda item: (item.signals.priority, -item.sequence),
        )

    def pop_next(self) -> ReviewEntry | None:
        """Remove and return highest priority; older entries win ties."""
        entry = self.peek_next()
        if entry is not None:
            self._entries.remove(entry)
        return entry

    def __len__(self) -> int:
        return len(self._entries)
