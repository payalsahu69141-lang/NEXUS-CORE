"""Orchestration API for the NEXUS-CORE UEL research components.

This facade coordinates existing modules; it is not a new trained model and
does not claim general-purpose intelligence. Observation, evidence review,
and candidate training remain explicit, separate operations.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Sequence

from .adaptation_pipeline import CandidateBuildResult, build_candidate as _build_candidate
from .contextual_reasoning import ContextualEvidence, ContextualReasoningReport, reason_over_temporal_evidence
from .engine import ObservationResult, Prediction, UELCore
from .experience import Experience
from .reasoning_verification import VerificationEvidence, VerificationReport, verify_hypotheses
from .review_queue import ReviewEntry
from .temporal_knowledge import TemporalKnowledgeBase


@dataclass(frozen=True)
class PipelineTransition:
    """One prediction followed by its separately supplied observed outcome."""
    prediction: Prediction
    observation: ObservationResult


class UELReasoningPipeline:
    """Single entry point over prediction, memory, review, and evidence tools.

    Candidate training operates on a deep copy and never replaces the active
    model. Knowledge reasoning and hypothesis verification do not edit claims.
    """
    def __init__(self, core: UELCore, *, knowledge: TemporalKnowledgeBase | None = None) -> None:
        if not isinstance(core, UELCore):
            raise TypeError("core must be a UELCore instance")
        if knowledge is not None and not isinstance(knowledge, TemporalKnowledgeBase):
            raise TypeError("knowledge must be a TemporalKnowledgeBase instance")
        self.core = core
        self.knowledge = knowledge

    def run_transition(
        self, state: Sequence[float], action: str, observed_state: Sequence[float],
        *, context: Sequence[float] = (), evidence_conflict: float = 0.0,
        source: str = "synthetic", verified: bool = True,
    ) -> PipelineTransition:
        """Predict first, then record the caller-supplied outcome and EAM review."""
        prediction = self.core.predict(state, action, context)
        observation = self.core.observe(
            prediction, observed_state, evidence_conflict=evidence_conflict,
            source=source, verified=verified,
        )
        return PipelineTransition(prediction=prediction, observation=observation)

    def next_review(self, *, consume: bool = False) -> ReviewEntry | None:
        """Inspect the highest-priority item; remove it only when explicitly requested."""
        return self.core.review_queue.pop_next() if consume else self.core.review_queue.peek_next()

    def reason(
        self, *, subject: str, relation: str, as_of: datetime,
        context_tags: Iterable[str] = (),
        evidence_contexts: Iterable[ContextualEvidence] = (),
    ) -> ContextualReasoningReport:
        """Compare temporally active knowledge claims for the supplied context."""
        if self.knowledge is None:
            raise RuntimeError("contextual reasoning requires a TemporalKnowledgeBase")
        return reason_over_temporal_evidence(
            self.knowledge, subject=subject, relation=relation, as_of=as_of,
            context_tags=context_tags, evidence_contexts=evidence_contexts,
        )

    @staticmethod
    def verify(
        evidence: Iterable[VerificationEvidence], *,
        min_reviewed_evidence: int = 2, min_distinct_sources: int = 2,
    ) -> VerificationReport:
        """Classify explicit hypotheses from caller-supplied reviewed evidence."""
        return verify_hypotheses(
            evidence, min_reviewed_evidence=min_reviewed_evidence,
            min_distinct_sources=min_distinct_sources,
        )

    def build_candidate(
        self, training_experiences: Sequence[Experience],
        validation_experiences: Sequence[Experience], **training_options: object,
    ) -> CandidateBuildResult:
        """Build an isolated candidate without promoting or mutating the active model."""
        return _build_candidate(
            self.core.model, training_experiences, validation_experiences,
            **training_options,
        )
