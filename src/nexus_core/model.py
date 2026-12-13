"""PyTorch transition predictor for the first UEL research engine."""
from __future__ import annotations

from typing import Sequence

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - exercised only without training extra
    raise ImportError(
        "The NEXUS-CORE neural model requires PyTorch. Install with: "
        "pip install -e '.[training]'"
    ) from exc

from .experience import STATE_DIM

DEFAULT_ACTIONS = ("WATER", "WAIT", "MORE_LIGHT", "LESS_LIGHT")


class UELTransitionModel(nn.Module):
    """Predict the next normalized state from state, event, context and memory.

    Inputs are scaled to [0, 1]. The model predicts a normalized next state.
    This is a research baseline, not evidence of general intelligence.
    """

    def __init__(
        self,
        action_vocabulary: Sequence[str] = DEFAULT_ACTIONS,
        context_dim: int = 0,
        hidden_dim: int = 64,
        memory_dim: int = STATE_DIM,
        use_event: bool = True,
        use_memory: bool = True,
    ) -> None:
        super().__init__()
        if not action_vocabulary or len(set(action_vocabulary)) != len(action_vocabulary):
            raise ValueError("action_vocabulary must be non-empty and unique")
        if context_dim < 0 or hidden_dim < 1 or memory_dim < 1:
            raise ValueError("invalid model dimensions")
        self.action_vocabulary = tuple(action_vocabulary)
        self.action_to_index = {name: i for i, name in enumerate(self.action_vocabulary)}
        self.context_dim = context_dim
        self.memory_dim = memory_dim
        self.use_event = use_event
        self.use_memory = use_memory
        input_dim = STATE_DIM + (len(self.action_vocabulary) if use_event else 0) + context_dim + (memory_dim if use_memory else 0)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2 or 1),
            nn.GELU(),
            nn.Linear(hidden_dim // 2 or 1, STATE_DIM),
            nn.Sigmoid(),
        )

    def forward(
        self,
        state: torch.Tensor,
        action_index: torch.Tensor,
        context: torch.Tensor | None = None,
        memory_summary: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if state.ndim != 2 or state.shape[1] != STATE_DIM:
            raise ValueError(f"state must have shape [batch, {STATE_DIM}]")
        batch = state.shape[0]
        if action_index.ndim != 1 or action_index.shape[0] != batch:
            raise ValueError("action_index must have shape [batch]")
        if self.use_event:
            action = torch.nn.functional.one_hot(
                action_index.long(), num_classes=len(self.action_vocabulary)
            ).to(dtype=state.dtype, device=state.device)
        else:
            action = state.new_zeros((batch, 0))
        if self.context_dim:
            if context is None or context.shape != (batch, self.context_dim):
                raise ValueError("context tensor has incorrect shape")
        else:
            context = state.new_zeros((batch, 0))
        if memory_summary is None:
            memory_summary = state.new_zeros((batch, self.memory_dim))
        if memory_summary.shape != (batch, self.memory_dim):
            raise ValueError("memory_summary tensor has incorrect shape")
        if not self.use_memory:
            memory_summary = state.new_zeros((batch, 0))
        features = torch.cat((state, action, context, memory_summary), dim=1)
        return self.network(features)

    def encode_actions(self, actions: Sequence[str], device: torch.device | None = None) -> torch.Tensor:
        try:
            indices = [self.action_to_index[action] for action in actions]
        except KeyError as exc:
            raise ValueError(f"unknown action: {exc.args[0]}") from exc
        return torch.tensor(indices, dtype=torch.long, device=device)
