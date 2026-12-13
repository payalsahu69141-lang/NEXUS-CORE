"""Mobile-friendly FastAPI test interface for the NEXUS-CORE transition model."""
from __future__ import annotations

from pathlib import Path
import threading
from typing import Literal, Sequence

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .experiment import generate_experiment_data
from .model import UELTransitionModel
from .simulator import Action, State, step as simulator_step
from .training import evaluate_model, train_model


ACTIONS = tuple(action.value for action in Action)
STATIC_DIR = Path(__file__).parent / "web_static"


class TrainRequest(BaseModel):
    epochs: int = Field(default=12, ge=1, le=50)


class StepRequest(BaseModel):
    state: list[float]
    action: Literal["WATER", "WAIT", "MORE_LIGHT", "LESS_LIGHT"]
    memory: list[list[float]] = Field(default_factory=list)


def _validate_state(values: Sequence[float], label: str = "state") -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"{label} must contain exactly 3 values")
    converted = tuple(float(value) for value in values)
    if any(not torch.isfinite(torch.tensor(value)).item() or value < 0 or value > 100
           for value in converted):
        raise ValueError(f"{label} values must be finite and between 0 and 100")
    return converted  # type: ignore[return-value]


class ModelService:
    """Small synthetic-task model service; browser supplies its own episode memory."""

    def __init__(self) -> None:
        self.model = UELTransitionModel()
        self.trained = False
        self.lock = threading.RLock()
        self.last_metrics: dict[str, float | int] | None = None

    def train(self, epochs: int = 12) -> dict[str, float | int | str]:
        if not 1 <= epochs <= 50:
            raise ValueError("epochs must be between 1 and 50")
        with self.lock:
            torch.manual_seed(20261213)
            candidate = UELTransitionModel()
            data = generate_experiment_data(
                train_episodes=48,
                validation_episodes=12,
                test_episodes=12,
                steps_per_episode=12,
                seed=20261213,
            )
            losses = train_model(
                candidate, data.train, epochs=epochs, batch_size=32,
                learning_rate=1e-3, seed=20261213, device="cpu",
            )
            test_mse = evaluate_model(candidate, data.test, device="cpu")
            self.model = candidate
            self.trained = True
            self.last_metrics = {
                "epochs": epochs,
                "final_training_mse": float(losses[-1]),
                "held_out_test_mse": float(test_mse),
            }
            return {"status": "trained", **self.last_metrics}

    def predict(
        self, state: Sequence[float], action: str,
        memory: Sequence[Sequence[float]] = (),
    ) -> dict[str, object]:
        current = _validate_state(state)
        if action not in ACTIONS:
            raise ValueError(f"action must be one of: {', '.join(ACTIONS)}")
        history = [_validate_state(row, "memory item") for row in memory[-5:]]
        if history:
            summary = [sum(row[index] for row in history) / len(history) / 100.0
                       for index in range(3)]
        else:
            summary = [0.0, 0.0, 0.0]
        with self.lock:
            if not self.trained:
                raise RuntimeError("Train the demo model before asking for predictions")
            self.model.eval()
            with torch.no_grad():
                state_tensor = torch.tensor([[value / 100.0 for value in current]], dtype=torch.float32)
                action_tensor = self.model.encode_actions([action])
                context_tensor = torch.zeros((1, 0), dtype=torch.float32)
                memory_tensor = torch.tensor([summary], dtype=torch.float32)
                result = self.model(state_tensor, action_tensor, context_tensor, memory_tensor)[0]
                predicted = [round(float(value) * 100.0, 2) for value in result.tolist()]
        return {"predicted_state": predicted, "memory_summary": [round(v * 100.0, 2) for v in summary]}

    def step(self, request: StepRequest) -> dict[str, object]:
        prediction = self.predict(request.state, request.action, request.memory)
        current = _validate_state(request.state)
        actual = simulator_step(
            State(*current), Action(request.action)
        ).as_tuple()
        predicted = prediction["predicted_state"]
        errors = [round(abs(float(p) - float(a)), 2) for p, a in zip(predicted, actual)]
        return {
            **prediction,
            "actual_state": [round(value, 2) for value in actual],
            "absolute_error": errors,
            "mean_absolute_error": round(sum(errors) / len(errors), 2),
        }


service = ModelService()
app = FastAPI(
    title="NEXUS-CORE Mobile Test App",
    description="Interactive test interface for the synthetic UEL transition-model research prototype.",
    version="0.1.0",
)


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, object]:
    return {"status": "ok", "model_trained": service.trained, "metrics": service.last_metrics}


@app.post("/api/train")
def train_endpoint(request: TrainRequest) -> dict[str, object]:
    try:
        return service.train(request.epochs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/step")
def step_endpoint(request: StepRequest) -> dict[str, object]:
    try:
        return service.step(request)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
