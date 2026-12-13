"""Small, reproducible training utilities for UEL transition prediction."""
from __future__ import annotations

import random
from collections.abc import Sequence

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Training requires PyTorch. Install with: pip install -e '.[training]'"
    ) from exc

from .experience import Experience
from .model import UELTransitionModel


def _batch_tensors(
    model: UELTransitionModel,
    records: Sequence[Experience],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not records:
        raise ValueError("at least one experience is required")
    states = torch.tensor(
        [[v / 100.0 for v in item.previous_state] for item in records],
        dtype=torch.float32,
        device=device,
    )
    actions = model.encode_actions([item.action for item in records], device=device)
    targets = torch.tensor(
        [[v / 100.0 for v in item.observed_state] for item in records],
        dtype=torch.float32,
        device=device,
    )
    if model.context_dim:
        contexts = []
        for item in records:
            if len(item.context) != model.context_dim:
                raise ValueError("experience context dimension does not match model")
            contexts.append(item.context)
        context = torch.tensor(contexts, dtype=torch.float32, device=device)
    else:
        context = torch.zeros((len(records), 0), dtype=torch.float32, device=device)
    return states, actions, context, targets


def train_model(
    model: UELTransitionModel,
    experiences: Sequence[Experience],
    *,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 7,
    device: str = "cpu",
) -> list[float]:
    """Train on supplied transitions and return mean training MSE per epoch.

    Keep validation/test episodes separate at the caller; this helper does not
    split data automatically and does not authorize production model updates.
    """
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    if not experiences:
        raise ValueError("experiences cannot be empty")
    target_device = torch.device(device)
    model.to(target_device)
    states, actions, contexts, targets = _batch_tensors(model, experiences, target_device)
    memory = torch.zeros(
        (len(experiences), model.memory_dim), dtype=states.dtype, device=target_device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    random.seed(seed)
    history: list[float] = []

    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(experiences), generator=generator).tolist()
        total_loss = 0.0
        seen = 0
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            index = torch.tensor(indices, dtype=torch.long, device=target_device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(
                states[index], actions[index], contexts[index], memory[index]
            )
            loss = loss_fn(predictions, targets[index])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().item()) * len(indices)
            seen += len(indices)
        history.append(total_loss / seen)
    return history


@torch.no_grad()
def evaluate_model(
    model: UELTransitionModel,
    experiences: Sequence[Experience],
    *,
    device: str = "cpu",
) -> float:
    """Return normalized-state MSE on a caller-supplied held-out set."""
    target_device = torch.device(device)
    model.to(target_device)
    states, actions, contexts, targets = _batch_tensors(model, experiences, target_device)
    memory = torch.zeros(
        (len(experiences), model.memory_dim), dtype=states.dtype, device=target_device
    )
    model.eval()
    predictions = model(states, actions, contexts, memory)
    return float(nn.functional.mse_loss(predictions, targets).item())
