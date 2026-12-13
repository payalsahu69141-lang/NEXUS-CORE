"""Reproducible Experiment 001 data generation and model ablations."""
from __future__ import annotations

from dataclasses import dataclass
import random

from .experience import Experience
from .simulator import Action, State, step


@dataclass(frozen=True)
class ExperimentData:
    train: tuple[Experience, ...]
    validation: tuple[Experience, ...]
    test: tuple[Experience, ...]


@dataclass(frozen=True)
class ModelScore:
    validation_mse: float
    test_mse: float
    test_mse_by_action: dict[str, float]


@dataclass(frozen=True)
class ExperimentReport:
    persistence_test_mse: float
    models: dict[str, ModelScore]


def _episode(episode_id: str, *, seed: int, steps: int) -> list[Experience]:
    rng = random.Random(seed)
    state = State(
        moisture=rng.uniform(10.0, 90.0),
        light=rng.uniform(10.0, 90.0),
        growth=rng.uniform(0.0, 30.0),
    )
    records: list[Experience] = []
    for step_index in range(steps):
        action = rng.choice(tuple(Action))
        next_state = step(state, action)
        # Persistence is a transparent reference prediction, not a learned model output.
        records.append(
            Experience(
                previous_state=state.as_tuple(),
                action=action.value,
                predicted_state=state.as_tuple(),
                observed_state=next_state.as_tuple(),
                source="synthetic_simulator",
                model_version="simulator-reference",
                verified=True,
                episode_id=episode_id,
                timestamp=f"{episode_id}-step-{step_index:04d}",
            )
        )
        state = next_state
    return records


def generate_experiment_data(
    *,
    train_episodes: int = 120,
    validation_episodes: int = 24,
    test_episodes: int = 32,
    steps_per_episode: int = 20,
    seed: int = 2026,
) -> ExperimentData:
    """Create deterministic, disjoint episode splits."""
    counts = (train_episodes, validation_episodes, test_episodes, steps_per_episode)
    if any(value < 1 for value in counts):
        raise ValueError("episode counts and steps_per_episode must be positive")
    rng = random.Random(seed)
    total = train_episodes + validation_episodes + test_episodes
    episode_seeds = [rng.randrange(0, 2**31) for _ in range(total)]
    episodes = [
        _episode(f"episode-{index:04d}", seed=episode_seed, steps=steps_per_episode)
        for index, episode_seed in enumerate(episode_seeds)
    ]
    train_end = train_episodes
    validation_end = train_episodes + validation_episodes
    return ExperimentData(
        train=tuple(item for episode in episodes[:train_end] for item in episode),
        validation=tuple(
            item for episode in episodes[train_end:validation_end] for item in episode
        ),
        test=tuple(item for episode in episodes[validation_end:] for item in episode),
    )


def _normalized_mse(model, records: tuple[Experience, ...], device: str) -> float:
    import torch
    from .training import _batch_tensors

    target_device = torch.device(device)
    states, actions, contexts, targets, memory = _batch_tensors(
        model, records, target_device
    )
    model.eval()
    with torch.no_grad():
        prediction = model(states, actions, contexts, memory)
        return float(torch.nn.functional.mse_loss(prediction, targets).item())


def _persistence_mse(records: tuple[Experience, ...]) -> float:
    errors = [
        (previous - observed) ** 2
        for item in records
        for previous, observed in zip(item.previous_state, item.observed_state)
    ]
    return sum(errors) / len(errors) / (100.0**2)


def run_experiment_001(
    *,
    seed: int = 2026,
    epochs: int = 20,
    batch_size: int = 32,
    device: str = "cpu",
    data: ExperimentData | None = None,
) -> ExperimentReport:
    """Train four ablations and score them on held-out episodes.

    A: state-only; B: state + episodic summary; C: state + event;
    D: state + event + episodic summary. D tests the combined UEL predictor
    inputs; it does not yet test EAM-guided parameter adaptation.
    """
    import torch
    from .model import UELTransitionModel
    from .training import evaluate_model, train_model

    dataset = data or generate_experiment_data(seed=seed)
    configurations = {
        "A_state_only": (False, False),
        "B_state_memory": (False, True),
        "C_state_event": (True, False),
        "D_state_event_memory": (True, True),
    }
    scores: dict[str, ModelScore] = {}
    for index, (name, (use_event, use_memory)) in enumerate(configurations.items()):
        torch.manual_seed(seed + index)
        model = UELTransitionModel(use_event=use_event, use_memory=use_memory)
        train_model(
            model, dataset.train, epochs=epochs, batch_size=batch_size,
            seed=seed + index, device=device,
        )
        validation_mse = evaluate_model(model, dataset.validation, device=device)
        test_mse = evaluate_model(model, dataset.test, device=device)
        observed_actions = sorted({item.action for item in dataset.test})
        by_action = {
            action: _normalized_mse(
                model, tuple(item for item in dataset.test if item.action == action), device
            )
            for action in observed_actions
        }
        scores[name] = ModelScore(validation_mse, test_mse, by_action)
    return ExperimentReport(_persistence_mse(dataset.test), scores)
