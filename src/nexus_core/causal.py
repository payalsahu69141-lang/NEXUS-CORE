"""Paired-intervention analysis for causal hypotheses.

This estimates a simple average outcome difference only from verified,
approximately matched starting conditions. It does not infer causality from
passive correlations and does not establish general causal identification.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class InterventionRecord:
    initial_state: tuple[float, ...]
    action: str
    outcome: tuple[float, ...]
    context: tuple[float, ...] = ()
    verified: bool = True

    def __post_init__(self) -> None:
        if not self.action:
            raise ValueError("action must be non-empty")
        if not self.initial_state or not self.outcome:
            raise ValueError("initial_state and outcome must not be empty")
        if any(not 0.0 <= value <= 100.0 for value in self.initial_state + self.outcome):
            raise ValueError("state values must be between 0 and 100")


@dataclass(frozen=True)
class EffectEstimate:
    treatment_action: str
    control_action: str
    mean_effect: tuple[float, ...]
    matched_pairs: int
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
    """Compare outcomes for matched initial states and contexts."""
    if treatment_action == control_action:
        raise ValueError("treatment and control actions must differ")
    if state_tolerance < 0 or context_tolerance < 0 or min_pairs < 1:
        raise ValueError("tolerances must be non-negative and min_pairs positive")
    verified = [record for record in records if record.verified]
    treated = [r for r in verified if r.action == treatment_action]
    controls = [r for r in verified if r.action == control_action]
    used_controls: set[int] = set()
    differences: list[tuple[float, ...]] = []

    for treatment in treated:
        for index, control in enumerate(controls):
            if index in used_controls:
                continue
            if len(treatment.initial_state) != len(control.initial_state):
                continue
            if len(treatment.outcome) != len(control.outcome):
                continue
            if len(treatment.context) != len(control.context):
                continue
            state_match = all(
                abs(a - b) <= state_tolerance
                for a, b in zip(treatment.initial_state, control.initial_state)
            )
            context_match = all(
                abs(a - b) <= context_tolerance
                for a, b in zip(treatment.context, control.context)
            )
            if state_match and context_match:
                differences.append(tuple(
                    a - b for a, b in zip(treatment.outcome, control.outcome)
                ))
                used_controls.add(index)
                break

    if len(differences) < min_pairs:
        raise ValueError("insufficient matched verified intervention pairs")

    effect = tuple(
        sum(pair[dimension] for pair in differences) / len(differences)
        for dimension in range(len(differences[0]))
    )
    return EffectEstimate(
        treatment_action=treatment_action,
        control_action=control_action,
        mean_effect=effect,
        matched_pairs=len(differences),
        interpretation=(
            "estimated mean difference under matched recorded interventions; "
            "not proof of causality beyond this experimental setup"
        ),
    )
