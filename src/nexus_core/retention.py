"""Sequential learning retention benchmark with a replay comparison."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from .model import UELTransitionModel
from .sequential_task import SequentialTaskData
from .training import evaluate_model, train_model


@dataclass(frozen=True)
class RetentionReport:
    task_a_mse_after_a: float
    task_a_mse_after_b: float
    task_b_mse_after_b: float
    task_a_mse_after_b_with_replay: float
    task_b_mse_after_b_with_replay: float
    sequential_forgetting: float
    replay_forgetting: float
    replay_retention_gain: float
    task_a_train_examples: int
    task_b_train_examples: int
    task_a_test_examples: int
    task_b_test_examples: int


def _validate(data: SequentialTaskData) -> None:
    splits = (
        data.task_a_train, data.task_a_test,
        data.task_b_train, data.task_b_test,
    )
    if any(not split for split in splits):
        raise ValueError("all four task splits must be non-empty")
    ids = []
    for split in splits:
        if any(not item.verified for item in split):
            raise ValueError("retention evaluation accepts verified records only")
        episode_ids = {item.episode_id for item in split}
        if len(episode_ids) == 0:
            raise ValueError("each split must contain episode IDs")
        ids.append(episode_ids)
        if any(item.action != "WAIT" for item in split):
            raise ValueError("sequential benchmark supports only WAIT")
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if ids[i] & ids[j]:
                raise ValueError("episode IDs must be disjoint across all splits")
    if any(not 0.0 <= value <= 100.0
           for split in splits for item in split
           for value in (*item.previous_state, *item.observed_state)):
        raise ValueError("states must be in [0, 100]")


def run_retention_experiment(
    data: SequentialTaskData, *, seed: int = 8402,
    epochs_per_task: int = 20, batch_size: int = 32,
    learning_rate: float = 1e-3, hidden_dim: int = 32,
    device: str = "cpu",
) -> RetentionReport:
    """Compare sequential fine-tuning with rehearsal on synthetic tasks.

    Both arms start from identical initialization and first learn Task A.
    The sequential arm then trains only on Task B. The replay arm trains on
    Task B plus Task A rehearsal examples. This is a small diagnostic, not a
    comprehensive continual-learning benchmark.
    """
    import torch

    if epochs_per_task < 1 or batch_size < 1 or learning_rate <= 0 or hidden_dim < 1:
        raise ValueError("training settings must be positive")
    _validate(data)

    torch.manual_seed(seed)
    initial = UELTransitionModel(
        action_vocabulary=("WAIT",), hidden_dim=hidden_dim,
        use_event=False, use_memory=False,
    )
    sequential = deepcopy(initial)
    replay = deepcopy(initial)

    for model in (sequential, replay):
        train_model(model, data.task_a_train, epochs=epochs_per_task,
                    batch_size=batch_size, learning_rate=learning_rate,
                    seed=seed, device=device)

    a_after_a = evaluate_model(sequential, data.task_a_test, device=device)
    train_model(
        sequential, data.task_b_train, epochs=epochs_per_task,
        batch_size=batch_size, learning_rate=learning_rate,
        seed=seed + 1, device=device,
    )
    a_after_b = evaluate_model(sequential, data.task_a_test, device=device)
    b_after_b = evaluate_model(sequential, data.task_b_test, device=device)

    replay_records = tuple(data.task_a_train) + tuple(data.task_b_train)
    train_model(
        replay, replay_records, epochs=epochs_per_task,
        batch_size=batch_size, learning_rate=learning_rate,
        seed=seed + 1, device=device,
    )
    a_replay = evaluate_model(replay, data.task_a_test, device=device)
    b_replay = evaluate_model(replay, data.task_b_test, device=device)

    sequential_forgetting = a_after_b - a_after_a
    replay_forgetting = a_replay - a_after_a
    return RetentionReport(
        task_a_mse_after_a=a_after_a,
        task_a_mse_after_b=a_after_b,
        task_b_mse_after_b=b_after_b,
        task_a_mse_after_b_with_replay=a_replay,
        task_b_mse_after_b_with_replay=b_replay,
        sequential_forgetting=sequential_forgetting,
        replay_forgetting=replay_forgetting,
        replay_retention_gain=a_after_b - a_replay,
        task_a_train_examples=len(data.task_a_train),
        task_b_train_examples=len(data.task_b_train),
        task_a_test_examples=len(data.task_a_test),
        task_b_test_examples=len(data.task_b_test),
    )
