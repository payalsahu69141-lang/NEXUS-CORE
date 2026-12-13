"""UEL experience loop connecting prediction, observation, memory and EAM."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The UEL engine requires PyTorch. Install with: pip install -e '.[training]'"
    ) from exc

from .eam import ReviewSignals, score_experience
from .experience import Experience, STATE_DIM
from .memory import EpisodicMemory
from .model import UELTransitionModel
from .review_queue import EAMReviewQueue


@dataclass(frozen=True)
class Prediction:
    previous_state: tuple[float, ...]
    action: str
    predicted_state: tuple[float, ...]
    context: tuple[float, ...]


@dataclass(frozen=True)
class ObservationResult:
    experience: Experience
    review: ReviewSignals
    memory_size: int
    review_queue_size: int
    review_queued: bool


class UELCore:
    """A controlled observe/predict/verify loop around the transition model.

    Calling observe records evidence and queues a review item. It does not
    train, mutate model parameters, or deploy a new model automatically.
    """

    def __init__(
        self,
        model: UELTransitionModel,
        *,
        memory: EpisodicMemory | None = None,
        review_queue: EAMReviewQueue | None = None,
        memory_window: int = 5,
        device: str = "cpu",
    ) -> None:
        if model.memory_dim != STATE_DIM:
            raise ValueError(f"UELCore currently requires memory_dim={STATE_DIM}")
        if memory_window < 1:
            raise ValueError("memory_window must be at least 1")
        self.model = model
        self.memory = memory if memory is not None else EpisodicMemory()
        self.review_queue = review_queue if review_queue is not None else EAMReviewQueue()
        self.memory_window = memory_window
        self.device = torch.device(device)
        self.model.to(self.device)

    def _memory_summary(self) -> tuple[float, ...]:
        summary = self.memory.summarize(self.memory_window)
        return tuple(value / 100.0 for value in summary.state_mean)

    @torch.no_grad()
    def predict(
        self,
        state: Sequence[float],
        action: str,
        context: Sequence[float] = (),
    ) -> Prediction:
        previous = tuple(float(value) for value in state)
        context_values = tuple(float(value) for value in context)
        if len(previous) != STATE_DIM or any(not 0 <= value <= 100 for value in previous):
            raise ValueError(f"state must contain {STATE_DIM} values in [0, 100]")
        if len(context_values) != self.model.context_dim:
            raise ValueError("context dimension does not match model")
        state_tensor = torch.tensor(
            [[value / 100.0 for value in previous]], dtype=torch.float32, device=self.device
        )
        action_tensor = self.model.encode_actions([action], device=self.device)
        context_tensor = torch.tensor(
            [context_values], dtype=torch.float32, device=self.device
        )
        memory_tensor = torch.tensor(
            [self._memory_summary()], dtype=torch.float32, device=self.device
        )
        self.model.eval()
        normalized = self.model(
            state_tensor, action_tensor, context_tensor, memory_tensor
        )[0].cpu().tolist()
        predicted = tuple(float(value * 100.0) for value in normalized)
        return Prediction(previous, action, predicted, context_values)

    def observe(
        self,
        prediction: Prediction,
        observed_state: Sequence[float],
        *,
        evidence_conflict: float = 0.0,
        source: str = "synthetic",
        verified: bool = True,
    ) -> ObservationResult:
        record = Experience(
            previous_state=prediction.previous_state,
            action=prediction.action,
            predicted_state=prediction.predicted_state,
            observed_state=tuple(float(value) for value in observed_state),
            context=prediction.context,
            source=source,
            verified=verified,
        )
        prior_states = tuple(
            item.previous_state
            for item in self.memory.retrieve_recent(self.memory_window)
            if item.verified
        )
        review = score_experience(
            record,
            memory_states=prior_states,
            evidence_conflict=evidence_conflict,
        )
        self.memory.add(record)
        queued = self.review_queue.add(record, review)
        return ObservationResult(
            record, review, len(self.memory), len(self.review_queue), queued
        )
