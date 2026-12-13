"""Small, reproducible training utilities for UEL transition prediction."""
from __future__ import annotations

from collections.abc import Sequence
import math

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Training requires PyTorch. Install with: pip install -e '.[training]'"
    ) from exc

from .experience import Experience, STATE_DIM
from .model import UELTransitionModel


def _batch_tensors(
    model: UELTransitionModel,
    records: Sequence[Experience],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not records:
        raise ValueError("at least one experience is required")
    if any(not item.verified for item in records):
        raise ValueError("training/evaluation accepts verified experiences only")
    states = torch.tensor(
        [[v / 100.0 for v in item.previous_state] for item in records],
        dtype=torch.float32, device=device,
    )
    actions = model.encode_actions([item.action for item in records], device=device)
    targets = torch.tensor(
        [[v / 100.0 for v in item.observed_state] for item in records],
        dtype=torch.float32, device=device,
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

    if model.memory_dim != STATE_DIM:
        raise ValueError(f"episodic summary currently requires memory_dim={STATE_DIM}")
    memory_rows: list[list[float]] = []
    prior: list[tuple[float, ...]] = []
    active_episode: str | None = None
    for item in records:
        if item.episode_id != active_episode:
            prior = []
            active_episode = item.episode_id
        recent = prior[-5:]
        if recent:
            summary = [sum(row[i] for row in recent) / len(recent) / 100.0
                       for i in range(STATE_DIM)]
        else:
            summary = [0.0] * STATE_DIM
        memory_rows.append(summary)
        prior.append(item.observed_state)
    memory = torch.tensor(memory_rows, dtype=torch.float32, device=device)
    return states, actions, context, targets, memory


@torch.no_grad()
def compute_example_losses(
    model: UELTransitionModel,
    experiences: Sequence[Experience],
    *,
    device: str = "cpu",
) -> tuple[float, ...]:
    """Return per-example normalized MSE for verified records, without training."""
    target_device = torch.device(device)
    model.to(target_device)
    tensors = _batch_tensors(model, experiences, target_device)
    states, actions, contexts, targets, memory = tensors
    was_training = model.training
    model.eval()
    predictions = model(states, actions, contexts, memory)
    losses = ((predictions - targets) ** 2).mean(dim=1)
    if was_training:
        model.train()
    return tuple(float(value) for value in losses.cpu().tolist())


def train_model(
    model: UELTransitionModel,
    experiences: Sequence[Experience],
    *,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 7,
    device: str = "cpu",
    sampling_weights: Sequence[float] | None = None,
) -> list[float]:
    """Train with uniform ordering or optional weighted sampling with replacement.

    Weighted sampling changes which verified training examples appear in an
    epoch; it never consumes validation/test data or updates the baseline model.
    """
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    if not experiences:
        raise ValueError("experiences cannot be empty")
    target_device = torch.device(device)
    model.to(target_device)
    states, actions, contexts, targets, memory = _batch_tensors(
        model, experiences, target_device
    )
    weights_tensor = None
    if sampling_weights is not None:
        if len(sampling_weights) != len(experiences):
            raise ValueError("sampling_weights length must match experiences")
        values = [float(value) for value in sampling_weights]
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("sampling_weights must be finite and positive")
        weights_tensor = torch.tensor(values, dtype=torch.double, device="cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    history: list[float] = []

    for _ in range(epochs):
        model.train()
        if weights_tensor is None:
            order = torch.randperm(len(experiences), generator=generator).tolist()
        else:
            order = torch.multinomial(
                weights_tensor, num_samples=len(experiences), replacement=True,
                generator=generator,
            ).tolist()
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
    """Return normalized-state MSE on a caller-supplied held-out ordered set."""
    target_device = torch.device(device)
    model.to(target_device)
    states, actions, contexts, targets, memory = _batch_tensors(
        model, experiences, target_device
    )
    model.eval()
    predictions = model(states, actions, contexts, memory)
    return float(nn.functional.mse_loss(predictions, targets).item())
