"""Matched-intervention analysis for cautious causal hypotheses.

This module estimates outcome differences from verified, approximately matched
interventions. It does not infer causality from passive correlations or prove
causal identification outside a controlled experimental design.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class InterventionRecord:
    initial_state: tuple[float, ...]
    action: str
    outcome: tuple[float, ...]
    context: tuple[float, ...] = ()
    verified: bool = True

    def __post_init__(self) -> None:
        if not self.action.strip():
            raise ValueError("action must be non-empty")
        if not self.initial_state or not self.outcome:
            raise ValueError("initial_state and outcome must not be empty")
        if any(
            not math.isfinite(value) or not 0.0 <= value <= 100.0
            for value in self.initial_state + self.outcome
        ):
            raise ValueError("state and outcome values must be finite and between 0 and 100")
        if any(not math.isfinite(value) for value in self.context):
            raise ValueError("context values must be finite")


@dataclass(frozen=True)
class EffectEstimate:
    treatment_action: str
    control_action: str
    mean_effect: tuple[float, ...]
    sample_stddev: tuple[float, ...]
    standard_error: tuple[float, ...]
    matched_pairs: int
    mean_match_distance: float
    interpretation: str


def estimate_paired_effect(
    records: Iterable[InterventionRecord],
    *,
    treatment_action: str,
    control_action: str,
    state_tolerance: float = 1.0,
    context_tolerance: float = 1.0,
    min_pairs: int = 3,
) -> EffectEstimate:
    """Estimate paired outcome differences using globally closest valid pairs.

    Pairing is one-to-one. Candidate pairs are ordered by their normalized
    initial-state/context distance, then greedily selected. This improves on
    input-order matching but is not a mathematically optimal assignment solver.
    """
    if not treatment_action.strip() or not control_action.strip():
        raise ValueError("action names must be non-empty")
    if treatment_action == control_action:
        raise ValueError("treatment and control actions must differ")
    if (
        not math.isfinite(state_tolerance)
        or not math.isfinite(context_tolerance)
        or state_tolerance < 0
        or context_tolerance < 0
        or min_pairs < 1
    ):
        raise ValueError("tolerances must be finite and non-negative; min_pairs must be positive")

    verified = [record for record in records if record.verified]
    treated = [r for r in verified if r.action == treatment_action]
    controls = [r for r in verified if r.action == control_action]
    if not treated or not controls:
        raise ValueError("both treatment and control records are required")

    dimensions = {
        (len(r.initial_state), len(r.context), len(r.outcome))
        for r in treated + controls
    }
    if len(dimensions) != 1:
        raise ValueError("verified treatment and control records must have consistent dimensions")

    candidates: list[tuple[float, int, int, tuple[float, ...]]] = []
    for ti, treatment in enumerate(treated):
        for ci, control in enumerate(controls):
            state_deltas = tuple(
                abs(a - b)
                for a, b in zip(treatment.initial_state, control.initial_state)
            )
            context_deltas = tuple(
                abs(a - b) for a, b in zip(treatment.context, control.context)
            )
            if any(delta > state_tolerance for delta in state_deltas):
                continue
            if any(delta > context_tolerance for delta in context_deltas):
                continue

            normalized = []
            if state_tolerance > 0:
                normalized.extend(delta / state_tolerance for delta in state_deltas)
            elif any(state_deltas):
                continue
            if context_tolerance > 0:
                normalized.extend(delta / context_tolerance for delta in context_deltas)
            elif any(context_deltas):
                continue
            distance = (
                sum(normalized) / len(normalized) if normalized else 0.0
            )
            difference = tuple(
                a - b for a, b in zip(treatment.outcome, control.outcome)
            )
            candidates.append((distance, ti, ci, difference))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    used_treated: set[int] = set()
    used_controls: set[int] = set()
    selected: list[tuple[float, tuple[float, ...]]] = []
    for distance, ti, ci, difference in candidates:
        if ti in used_treated or ci in used_controls:
            continue
        used_treated.add(ti)
        used_controls.add(ci)
        selected.append((distance, difference))

    if len(selected) < min_pairs:
        raise ValueError("insufficient matched verified intervention pairs")

    count = len(selected)
    output_dim = len(selected[0][1])
    means = tuple(
        sum(pair[1][dimension] for pair in selected) / count
        for dimension in range(output_dim)
    )
    stddev = tuple(
        math.sqrt(
            sum((pair[1][dimension] - means[dimension]) ** 2 for pair in selected)
            / (count - 1)
        ) if count > 1 else 0.0
        for dimension in range(output_dim)
    )
    standard_error = tuple(value / math.sqrt(count) for value in stddev)

    return EffectEstimate(
        treatment_action=treatment_action,
        control_action=control_action,
        mean_effect=means,
        sample_stddev=stddev,
        standard_error=standard_error,
        matched_pairs=count,
        mean_match_distance=sum(item[0] for item in selected) / count,
        interpretation=(
            "estimated mean difference under matched recorded interventions; "
            "uncertainty summaries describe matched pairs only and do not prove "
            "causality beyond this experimental setup"
        ),
    )
