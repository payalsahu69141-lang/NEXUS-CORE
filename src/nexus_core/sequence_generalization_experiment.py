"""Delayed-sequence generalization experiment: GRU vs mean-memory baseline."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from .model import UELTransitionModel
from .sequence_model import UELSequenceModel
from .sequence_training import (
    train_sequence_model,
    evaluate_sequence_model_episode_ends,
)
from .sequence_generalization_task import SequenceGeneralizationData
from .training import train_model, compute_example_losses


@dataclass(frozen=True)
class SequenceGeneralizationReport:
    mean_memory_validation_final_mse: float
    recurrent_validation_final_mse: float
    mean_memory_test_final_mse: float
    recurrent_test_final_mse: float
    validation_episodes: int
    test_episodes: int
    train_max_steps: int
    test_max_steps: int

    @property
    def test_mse_difference(self) -> float:
        """Recurrent minus mean-memory final-step MSE; negative favors recurrent."""
        return self.recurrent_test_final_mse - self.mean_memory_test_final_mse


def _episode_end_indices(records):
    if not records:
        raise ValueError("records cannot be empty")
    seen: set[str] = set()
    previous = None
    ends = []
    for index, item in enumerate(records):
        if item.episode_id != previous:
            if item.episode_id in seen:
                raise ValueError("episodes must be contiguous")
            seen.add(item.episode_id)
            previous = item.episode_id
        if index == len(records) - 1 or records[index + 1].episode_id != item.episode_id:
            ends.append(index)
    return ends


def _mean_memory_final_mse(model, records, device: str) -> float:
    losses = compute_example_losses(model, records, device=device)
    indices = _episode_end_indices(records)
    return sum(losses[index] for index in indices) / len(indices)


def run_sequence_generalization_experiment(
    data: SequenceGeneralizationData,
    *,
    seed: int = 42017,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_dim: int = 48,
    device: str = "cpu",
) -> SequenceGeneralizationReport:
    if epochs < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("training settings must be positive and finite")
    splits = (data.train, data.validation, data.test)
    episode_sets = [{item.episode_id for item in split} for split in splits]
    if any(not split for split in splits):
        raise ValueError("all data splits must be non-empty")
    if (episode_sets[0] & episode_sets[1] or episode_sets[0] & episode_sets[2]
            or episode_sets[1] & episode_sets[2]):
        raise ValueError("episode IDs must be disjoint")
    if any(item.action != "WAIT" for split in splits for item in split):
        raise ValueError("delayed-order task supports WAIT only")
    if data.test_max_steps <= data.train_max_steps:
        raise ValueError("test sequences must be longer than training sequences")

    torch.manual_seed(seed)
    baseline = UELTransitionModel(
        action_vocabulary=("WAIT",), hidden_dim=hidden_dim,
        use_event=False, use_memory=True,
    )
    recurrent = UELSequenceModel(
        action_vocabulary=("WAIT",), hidden_dim=hidden_dim,
        history_dim=32, max_history=8,
    )
    train_model(
        baseline, data.train, epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, seed=seed, device=device,
    )
    train_sequence_model(
        recurrent, data.train, epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, seed=seed, device=device,
    )
    return SequenceGeneralizationReport(
        mean_memory_validation_final_mse=_mean_memory_final_mse(
            baseline, data.validation, device
        ),
        recurrent_validation_final_mse=evaluate_sequence_model_episode_ends(
            recurrent, data.validation, device=device
        ),
        mean_memory_test_final_mse=_mean_memory_final_mse(
            baseline, data.test, device
        ),
        recurrent_test_final_mse=evaluate_sequence_model_episode_ends(
            recurrent, data.test, device=device
        ),
        validation_episodes=len(episode_sets[1]),
        test_episodes=len(episode_sets[2]),
        train_max_steps=data.train_max_steps,
        test_max_steps=data.test_max_steps,
    )
