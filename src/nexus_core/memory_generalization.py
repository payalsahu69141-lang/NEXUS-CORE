"""Controlled memory/no-memory comparison on a history-dependent task."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .experience import Experience
from .history_task import HistoryTaskData
from .model import UELTransitionModel
from .training import evaluate_model, train_model


@dataclass(frozen=True)
class MemoryGeneralizationReport:
    no_memory_validation_mse: float
    memory_validation_mse: float
    no_memory_test_mse: float
    memory_test_mse: float
    relative_test_improvement: float
    no_memory_test_mse_by_mode: dict[str, float]
    memory_test_mse_by_mode: dict[str, float]
    training_examples: int
    validation_examples: int
    test_examples: int
    training_episode_ids: frozenset[str]
    validation_episode_ids: frozenset[str]
    test_episode_ids: frozenset[str]


def _validate_splits(data: HistoryTaskData) -> None:
    splits = (data.train, data.validation, data.test)
    if any(not split for split in splits):
        raise ValueError("train, validation and test splits must be non-empty")
    episode_sets: list[set[str]] = []
    for split in splits:
        if any(not item.verified for item in split):
            raise ValueError("memory evaluation accepts verified experiences only")
        ids = [item.episode_id for item in split]
        seen: set[str] = set()
        previous: str | None = None
        for episode_id in ids:
            if episode_id != previous:
                if episode_id in seen:
                    raise ValueError("each episode must be contiguous within a split")
                seen.add(episode_id)
                previous = episode_id
        episode_sets.append(seen)
    if (episode_sets[0] & episode_sets[1] or episode_sets[0] & episode_sets[2]
            or episode_sets[1] & episode_sets[2]):
        raise ValueError("train, validation and test episode IDs must be disjoint")
    if any(item.action != "WAIT" for split in splits for item in split):
        raise ValueError("history task currently supports only the WAIT action")


def _mode_records(records: Sequence[Experience], mode: str) -> tuple[Experience, ...]:
    signal = 20.0 if mode == "low" else 80.0
    selected: list[Experience] = []
    current: list[Experience] = []
    for item in records:
        if current and item.episode_id != current[0].episode_id:
            if current[0].observed_state[0] == signal:
                selected.extend(current)
            current = []
        current.append(item)
    if current and current[0].observed_state[0] == signal:
        selected.extend(current)
    return tuple(selected)


def run_memory_generalization(
    data: HistoryTaskData, *, seed: int = 7301, epochs: int = 30,
    batch_size: int = 32, learning_rate: float = 1e-3,
    hidden_dim: int = 48, device: str = "cpu",
) -> MemoryGeneralizationReport:
    """Train paired memory ablations and report held-out performance.

    This controlled synthetic comparison does not prove memory improves
    general intelligence or real-world learning.
    """
    import torch

    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or hidden_dim < 1:
        raise ValueError("training settings must be positive")
    _validate_splits(data)
    torch.manual_seed(seed)
    no_memory = UELTransitionModel(
        action_vocabulary=("WAIT",), hidden_dim=hidden_dim, use_memory=False
    )
    torch.manual_seed(seed)
    with_memory = UELTransitionModel(
        action_vocabulary=("WAIT",), hidden_dim=hidden_dim, use_memory=True
    )
    for model in (no_memory, with_memory):
        train_model(model, data.train, epochs=epochs, batch_size=batch_size,
                    learning_rate=learning_rate, seed=seed, device=device)

    no_val = evaluate_model(no_memory, data.validation, device=device)
    mem_val = evaluate_model(with_memory, data.validation, device=device)
    no_test = evaluate_model(no_memory, data.test, device=device)
    mem_test = evaluate_model(with_memory, data.test, device=device)
    improvement = (no_test - mem_test) / no_test if no_test > 0 else 0.0
    no_by_mode: dict[str, float] = {}
    mem_by_mode: dict[str, float] = {}
    for mode in ("low", "high"):
        subset = _mode_records(data.test, mode)
        if subset:
            no_by_mode[mode] = evaluate_model(no_memory, subset, device=device)
            mem_by_mode[mode] = evaluate_model(with_memory, subset, device=device)

    return MemoryGeneralizationReport(
        no_memory_validation_mse=no_val, memory_validation_mse=mem_val,
        no_memory_test_mse=no_test, memory_test_mse=mem_test,
        relative_test_improvement=improvement,
        no_memory_test_mse_by_mode=no_by_mode,
        memory_test_mse_by_mode=mem_by_mode,
        training_examples=len(data.train), validation_examples=len(data.validation),
        test_examples=len(data.test),
        training_episode_ids=frozenset(x.episode_id for x in data.train),
        validation_episode_ids=frozenset(x.episode_id for x in data.validation),
        test_episode_ids=frozenset(x.episode_id for x in data.test),
    )
