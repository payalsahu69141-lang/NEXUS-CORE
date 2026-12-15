"""Flexible numeric transition model for structured scientific time-series."""
from __future__ import annotations

from typing import Sequence

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "ScientificTransitionModel requires PyTorch. Install with: "
        "pip install -e '.[training]'"
    ) from exc


class ScientificTransitionModel(nn.Module):
    """Predict a next feature vector from a numeric state and event label.

    Inputs must be scaled by a scaler fitted on the training partition only.
    This model handles numeric structured data; it is not a text or multimodal
    foundation model.
    """

    def __init__(
        self,
        *,
        state_dim: int,
        action_vocabulary: Sequence[str],
        context_dim: int = 0,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if state_dim < 1 or context_dim < 0 or hidden_dim < 2:
            raise ValueError("invalid model dimensions")
        if not action_vocabulary or len(set(action_vocabulary)) != len(action_vocabulary):
            raise ValueError("action_vocabulary must be non-empty and unique")
        self.state_dim = state_dim
        self.context_dim = context_dim
        self.action_vocabulary = tuple(action_vocabulary)
        self.action_to_index = {name: index for index, name in enumerate(self.action_vocabulary)}
        input_dim = state_dim + len(self.action_vocabulary) + context_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, state_dim),
        )

    def forward(
        self,
        state: torch.Tensor,
        action_index: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if state.ndim != 2 or state.shape[1] != self.state_dim:
            raise ValueError(f"state must have shape [batch, {self.state_dim}]")
        batch = state.shape[0]
        if action_index.ndim != 1 or action_index.shape[0] != batch:
            raise ValueError("action_index must have shape [batch]")
        action = torch.nn.functional.one_hot(
            action_index.long(), num_classes=len(self.action_vocabulary)
        ).to(dtype=state.dtype, device=state.device)
        if self.context_dim:
            if context is None or context.shape != (batch, self.context_dim):
                raise ValueError("context tensor has incorrect shape")
        else:
            context = state.new_zeros((batch, 0))
        return self.network(torch.cat((state, action, context), dim=1))

    def encode_actions(
        self, actions: Sequence[str], device: torch.device | None = None
    ) -> torch.Tensor:
        try:
            indices = [self.action_to_index[action] for action in actions]
        except KeyError as exc:
            raise ValueError(f"unknown action: {exc.args[0]}") from exc
        return torch.tensor(indices, dtype=torch.long, device=device)
