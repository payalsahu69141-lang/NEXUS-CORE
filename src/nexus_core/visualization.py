"""Renderer-independent visual explanation contracts for SS-NEXUS.

This module describes visual scenes; it does not render graphics, access a
device, capture a screen, or execute actions. A trusted client renderer owns
presentation and platform permissions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math


_VISUAL_KINDS = {"diagram", "chart", "timeline", "scene_3d"}
_ELEMENT_KINDS = {"node", "label", "card", "marker", "mesh"}


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_finite(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")


@dataclass(frozen=True)
class VisualElement:
    """A renderer-neutral object or label in a visual explanation."""

    element_id: str
    label: str
    kind: str = "node"
    description: str = ""
    x: float | None = None
    y: float | None = None
    value: float | None = None
    unit: str = ""

    def __post_init__(self) -> None:
        _require_text(self.element_id, "element_id")
        _require_text(self.label, "label")
        if self.kind not in _ELEMENT_KINDS:
            raise ValueError(f"kind must be one of {sorted(_ELEMENT_KINDS)}")
        if self.x is not None:
            _require_finite(self.x, "x")
        if self.y is not None:
            _require_finite(self.y, "y")
        if (self.x is None) != (self.y is None):
            raise ValueError("x and y must be supplied together")
        if self.x is not None and not (0.0 <= self.x <= 1.0 and 0.0 <= self.y <= 1.0):
            raise ValueError("normalized x and y coordinates must be between 0 and 1")
        if self.value is not None:
            _require_finite(self.value, "value")


@dataclass(frozen=True)
class VisualConnection:
    """A directed connection between two visual elements."""

    source_id: str
    target_id: str
    label: str = ""

    def __post_init__(self) -> None:
        _require_text(self.source_id, "source_id")
        _require_text(self.target_id, "target_id")
        if self.source_id == self.target_id:
            raise ValueError("self-connections are not supported")


@dataclass(frozen=True)
class VisualDatum:
    """A single numeric point for a chart or metric visualization."""

    label: str
    value: float
    series: str = "default"

    def __post_init__(self) -> None:
        _require_text(self.label, "label")
        _require_text(self.series, "series")
        _require_finite(self.value, "value")


@dataclass(frozen=True)
class NarrationStep:
    """One synchronized narration/highlight step."""

    step_id: str
    narration: str
    highlight_ids: tuple[str, ...] = ()
    focus_id: str | None = None
    duration_ms: int = 0

    def __post_init__(self) -> None:
        _require_text(self.step_id, "step_id")
        _require_text(self.narration, "narration")
        if len(set(self.highlight_ids)) != len(self.highlight_ids):
            raise ValueError("highlight_ids must be unique")
        if self.focus_id is not None:
            _require_text(self.focus_id, "focus_id")
        if isinstance(self.duration_ms, bool) or not isinstance(self.duration_ms, int):
            raise ValueError("duration_ms must be an integer")
        if not 0 <= self.duration_ms <= 60_000:
            raise ValueError("duration_ms must be between 0 and 60000")


@dataclass(frozen=True)
class VisualExplanation:
    """Validated visual payload that an SS-NEXUS client can render."""

    explanation_id: str
    title: str
    summary: str
    visual_kind: str
    elements: tuple[VisualElement, ...] = ()
    connections: tuple[VisualConnection, ...] = ()
    data: tuple[VisualDatum, ...] = ()
    steps: tuple[NarrationStep, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.explanation_id, "explanation_id")
        _require_text(self.title, "title")
        _require_text(self.summary, "summary")
        if self.visual_kind not in _VISUAL_KINDS:
            raise ValueError(f"visual_kind must be one of {sorted(_VISUAL_KINDS)}")
        if len(self.elements) > 200:
            raise ValueError("an explanation may contain at most 200 elements")
        if len(self.connections) > 400:
            raise ValueError("an explanation may contain at most 400 connections")
        if len(self.data) > 2000:
            raise ValueError("an explanation may contain at most 2000 data points")
        if len(self.steps) > 100:
            raise ValueError("an explanation may contain at most 100 narration steps")

        element_ids = [item.element_id for item in self.elements]
        if len(set(element_ids)) != len(element_ids):
            raise ValueError("element_id values must be unique")
        known_ids = set(element_ids)
        for connection in self.connections:
            if connection.source_id not in known_ids or connection.target_id not in known_ids:
                raise ValueError("every connection must reference existing elements")
        step_ids = [item.step_id for item in self.steps]
        if len(set(step_ids)) != len(step_ids):
            raise ValueError("step_id values must be unique")
        for step in self.steps:
            referenced = set(step.highlight_ids)
            if step.focus_id is not None:
                referenced.add(step.focus_id)
            if not referenced.issubset(known_ids):
                raise ValueError("narration steps must reference existing elements")

        if self.visual_kind in {"diagram", "scene_3d"} and not self.elements:
            raise ValueError(f"{self.visual_kind} explanations require elements")
        if self.visual_kind == "chart" and not self.data:
            raise ValueError("chart explanations require numeric data")
        if self.visual_kind == "timeline" and not self.steps:
            raise ValueError("timeline explanations require narration steps")

    def to_dict(self) -> dict:
        """Return a JSON-compatible payload for a trusted client renderer."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize the payload while rejecting non-standard NaN/Infinity values."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)
