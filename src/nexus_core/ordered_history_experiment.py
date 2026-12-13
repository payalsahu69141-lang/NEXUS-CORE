"""Order-sensitive recurrent-vs-mean-memory experiment."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from .model import UELTransitionModel
from .ordered_history_task import OrderedHistoryData
from .sequence_model import UELSequenceModel
from .sequence_training import train_sequence_model, evaluate_sequence_model
from .training import train_model, evaluate_model


@dataclass(frozen=True)
class OrderedHistoryReport:
    mean_memory_validation_mse: float
    recurrent_validation_mse: float
    mean_memory_test_mse: float
    recurrent_test_mse: float
    mean_memory_order_probe_mse: float
    recurrent_order_probe_mse: float
    test_examples: int
    order_probe_examples: int


def run_ordered_history_experiment(
    data: OrderedHistoryData, *, seed: int = 9107, epochs: int = 30,
    batch_size: int = 32, learning_rate: float = 1e-3, hidden_dim: int = 48,
    device: str = "cpu",
) -> OrderedHistoryReport:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or hidden_dim < 1:
        raise ValueError("training settings must be positive")
    splits = (data.train, data.validation, data.test)
    episode_sets = [{x.episode_id for x in split} for split in splits]
    if any(not split for split in splits):
        raise ValueError("all data splits must be non-empty")
    if (episode_sets[0] & episode_sets[1] or episode_sets[0] & episode_sets[2]
            or episode_sets[1] & episode_sets[2]):
        raise ValueError("episode IDs must be disjoint")
    if any(x.action != "WAIT" for split in splits for x in split):
        raise ValueError("ordered-history task currently supports WAIT only")
    probe_ids = data.probe_episode_ids
    if not probe_ids or not probe_ids.issubset(episode_sets[2]):
        raise ValueError("order probe IDs must be a non-empty subset of test episodes")
    # Keep every step of each selected episode so the recurrent evaluator can
    # reconstruct the ordered prefix. Passing only the final row would erase
    # the history and accidentally turn the probe into a zero-history test.
    probe = tuple(x for x in data.test if x.episode_id in probe_ids)
    expected_steps = {
        episode_id: {f"{episode_id}-step-{index:02d}" for index in range(3)}
        for episode_id in probe_ids
    }
    actual_steps = {
        episode_id: {x.timestamp for x in probe if x.episode_id == episode_id}
        for episode_id in probe_ids
    }
    if any(actual_steps[episode_id] != expected_steps[episode_id]
           for episode_id in probe_ids):
        raise ValueError("each order-probe episode must contain its full ordered history")

    torch.manual_seed(seed)
    baseline = UELTransitionModel(action_vocabulary=("WAIT",), hidden_dim=hidden_dim,
                                  use_event=False, use_memory=True)
    recurrent = UELSequenceModel(action_vocabulary=("WAIT",), hidden_dim=hidden_dim,
                                 history_dim=32, max_history=5)
    train_model(baseline, data.train, epochs=epochs, batch_size=batch_size,
                learning_rate=learning_rate, seed=seed, device=device)
    train_sequence_model(recurrent, data.train, epochs=epochs, batch_size=batch_size,
                         learning_rate=learning_rate, seed=seed, device=device)
    return OrderedHistoryReport(
        mean_memory_validation_mse=evaluate_model(baseline, data.validation, device=device),
        recurrent_validation_mse=evaluate_sequence_model(recurrent, data.validation, device=device),
        mean_memory_test_mse=evaluate_model(baseline, data.test, device=device),
        recurrent_test_mse=evaluate_sequence_model(recurrent, data.test, device=device),
        mean_memory_order_probe_mse=evaluate_model(baseline, probe, device=device),
        recurrent_order_probe_mse=evaluate_sequence_model(recurrent, probe, device=device),
        test_examples=len(data.test), order_probe_examples=len(probe),
    )
