"""Leakage-aware training adapter for structured scientific transitions.

This is a bounded numeric predictor, not a language or multimodal model.
The caller must prepare chronological, independently-built partitions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence

from .scientific_data import ScientificTransition
from .scientific_model import ScientificTransitionModel
from .scientific_splits import TrainOnlyStandardizer

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install training dependencies: pip install -e '.[training]'") from exc


@dataclass(frozen=True)
class RegressionMetrics:
    mae: float
    rmse: float


@dataclass(frozen=True)
class ScientificTrainingResult:
    model: ScientificTransitionModel
    scaler: TrainOnlyStandardizer
    feature_names: tuple[str, ...]
    action_vocabulary: tuple[str, ...]
    validation_metrics: RegressionMetrics
    test_metrics: RegressionMetrics
    test_persistence_baseline: RegressionMetrics
    best_epoch: int


def _validate_partition(rows: Sequence[ScientificTransition], name: str,
                        feature_names: tuple[str, ...]) -> None:
    if not rows:
        raise ValueError(f"{name} partition must not be empty")
    for row in rows:
        if row.feature_names != feature_names:
            raise ValueError(f"{name} partition has inconsistent feature order")
        if len(row.previous_state) != len(feature_names) or len(row.observed_next_state) != len(feature_names):
            raise ValueError(f"{name} partition has an invalid state dimension")
        if any(not math.isfinite(float(v)) for v in (*row.previous_state, *row.observed_next_state)):
            raise ValueError(f"{name} partition contains non-finite values")


def _metrics(prediction: torch.Tensor, target: torch.Tensor) -> RegressionMetrics:
    error = prediction - target
    return RegressionMetrics(
        mae=float(error.abs().mean().item()),
        rmse=float(torch.sqrt(torch.mean(error.square())).item()),
    )


def train_scientific_transition_model(
    training: Sequence[ScientificTransition],
    validation: Sequence[ScientificTransition],
    test: Sequence[ScientificTransition],
    *,
    epochs: int = 40,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    hidden_dim: int = 128,
    patience: int = 7,
    seed: int = 7,
) -> ScientificTrainingResult:
    """Train a candidate, select by validation loss, and evaluate test once.

    All partitions must be chronological and created independently so no
    adjacent transition crosses a partition boundary. Scaling is fitted only
    from training previous/next states. This function never promotes or deploys
    the candidate model.
    """
    if epochs < 1 or batch_size < 1 or patience < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, patience and learning_rate must be positive")
    if not training:
        raise ValueError("training partition must not be empty")
    feature_names = training[0].feature_names
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError("training feature_names must be non-empty and unique")
    _validate_partition(training, "training", feature_names)
    _validate_partition(validation, "validation", feature_names)
    _validate_partition(test, "test", feature_names)

    actions = tuple(sorted({row.action for row in training}))
    if not actions:
        raise ValueError("training actions must not be empty")
    for name, rows in (("validation", validation), ("test", test)):
        unknown = sorted({row.action for row in rows} - set(actions))
        if unknown:
            raise ValueError(f"{name} contains actions absent from training: {unknown}")

    # Fit on training states only; validation and test never affect scaling.
    scaler = TrainOnlyStandardizer.fit(
        [state for row in training for state in (row.previous_state, row.observed_next_state)]
    )

    def tensors(rows: Sequence[ScientificTransition]):
        x = scaler.transform([row.previous_state for row in rows])
        y = scaler.transform([row.observed_next_state for row in rows])
        action_map = {name: index for index, name in enumerate(actions)}
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor([action_map[row.action] for row in rows], dtype=torch.long),
            torch.tensor(y, dtype=torch.float32),
        )

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_x, train_a, train_y = tensors(training)
    val_x, val_a, val_y = tensors(validation)
    test_x, test_a, test_y = tensors(test)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_x, train_a, train_y),
        batch_size=batch_size, shuffle=True, generator=generator,
    )

    model = ScientificTransitionModel(
        state_dim=len(feature_names), action_vocabulary=actions, hidden_dim=hidden_dim,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    best_state = None
    best_val = float("inf")
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_a, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x, batch_a), batch_y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_x, val_a), val_y).item())
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("training did not produce a valid candidate")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prediction = model(val_x, val_a)
        test_prediction = model(test_x, test_a)
        baseline_prediction = test_x

    return ScientificTrainingResult(
        model=model,
        scaler=scaler,
        feature_names=feature_names,
        action_vocabulary=actions,
        validation_metrics=_metrics(val_prediction, val_y),
        test_metrics=_metrics(test_prediction, test_y),
        test_persistence_baseline=_metrics(baseline_prediction, test_y),
        best_epoch=best_epoch,
    )
