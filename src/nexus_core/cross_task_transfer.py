"""Controlled synthetic cross-task transfer for recurrent UEL models."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .sequence_generalization_task import generate_sequence_generalization_data
from .sequence_transfer_task import generate_sequence_transfer_data
from .sequence_model import UELSequenceModel
from .sequence_training import train_sequence_model, evaluate_sequence_model_episode_ends


@dataclass(frozen=True)
class TransferDirectionResult:
    source_family: str
    target_family: str
    target_only_validation_mse: float
    transferred_validation_mse: float
    target_only_test_mse: float
    transferred_test_mse: float

    @property
    def validation_transfer_delta(self) -> float:
        """Transferred minus target-only validation MSE; negative favors transfer."""
        return self.transferred_validation_mse - self.target_only_validation_mse

    @property
    def test_transfer_delta(self) -> float:
        """Transferred minus target-only test MSE; negative favors transfer."""
        return self.transferred_test_mse - self.target_only_test_mse


@dataclass(frozen=True)
class CrossTaskTransferReport:
    directions: tuple[TransferDirectionResult, ...]
    seed: int
    epochs: int
    target_train_episodes: int


def _run_direction(source, target, *, source_name: str, target_name: str,
                   seed: int, epochs: int, batch_size: int,
                   learning_rate: float, hidden_dim: int, device: str):
    # Identical architecture and initial weights make target-only vs transfer
    # comparisons paired. Only the transfer arm receives source-task training.
    torch.manual_seed(seed)
    transferred = UELSequenceModel(
        action_vocabulary=("WAIT",), hidden_dim=hidden_dim,
        history_dim=32, max_history=8,
    )
    torch.manual_seed(seed)
    target_only = UELSequenceModel(
        action_vocabulary=("WAIT",), hidden_dim=hidden_dim,
        history_dim=32, max_history=8,
    )

    train_sequence_model(
        transferred, source.train, epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, seed=seed, device=device,
    )
    train_sequence_model(
        transferred, target.train, epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, seed=seed + 1, device=device,
    )
    train_sequence_model(
        target_only, target.train, epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, seed=seed + 1, device=device,
    )

    values = (
        evaluate_sequence_model_episode_ends(target_only, target.validation, device=device),
        evaluate_sequence_model_episode_ends(transferred, target.validation, device=device),
        evaluate_sequence_model_episode_ends(target_only, target.test, device=device),
        evaluate_sequence_model_episode_ends(transferred, target.test, device=device),
    )
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("cross-task transfer produced invalid metrics")
    return TransferDirectionResult(
        source_family=source_name, target_family=target_name,
        target_only_validation_mse=values[0],
        transferred_validation_mse=values[1],
        target_only_test_mse=values[2],
        transferred_test_mse=values[3],
    )


def run_cross_task_transfer_experiment(
    *, seed: int = 20261215, train_episodes: int = 80,
    validation_episodes: int = 20, test_episodes: int = 20,
    epochs: int = 10, batch_size: int = 32,
    learning_rate: float = 1e-3, hidden_dim: int = 48,
    device: str = "cpu",
) -> CrossTaskTransferReport:
    """Compare target-only learning with source-pretrained then target-finetuned.

    Both directions use the same target data and identical model initialization.
    Validation is the primary comparison. Test scores are descriptive and
    should not be used to tune settings. Data and tasks are synthetic.
    """
    integer_values = (train_episodes, validation_episodes, test_episodes,
                      epochs, batch_size, hidden_dim, seed)
    if any(not isinstance(value, int) or isinstance(value, bool)
           for value in integer_values):
        raise ValueError("seed, episode counts, and training dimensions must be integers")
    if any(value < 1 for value in integer_values[:6]):
        raise ValueError("episode counts and training dimensions must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")

    delayed = generate_sequence_generalization_data(
        train_episodes=train_episodes,
        validation_episodes=validation_episodes,
        test_episodes=test_episodes,
        seed=seed + 101,
    )
    variable = generate_sequence_transfer_data(
        train_episodes=train_episodes,
        validation_episodes=validation_episodes,
        test_episodes=test_episodes,
        seed=seed + 202,
    )
    common = dict(seed=seed, epochs=epochs, batch_size=batch_size,
                  learning_rate=learning_rate, hidden_dim=hidden_dim, device=device)
    directions = (
        _run_direction(delayed, variable, source_name="delayed_order",
                       target_name="variable_token", **common),
        _run_direction(variable, delayed, source_name="variable_token",
                       target_name="delayed_order", **common),
    )
    return CrossTaskTransferReport(
        directions=directions, seed=seed, epochs=epochs,
        target_train_episodes=train_episodes,
    )
