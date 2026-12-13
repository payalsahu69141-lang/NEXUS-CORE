import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")

from nexus_core.web_app import ModelService, StepRequest, _validate_state


def test_validate_state_requires_three_finite_bounded_values():
    assert _validate_state((1, 2, 3)) == (1.0, 2.0, 3.0)
    with pytest.raises(ValueError, match="exactly 3"):
        _validate_state((1, 2))
    with pytest.raises(ValueError, match="finite"):
        _validate_state((1, float("nan"), 3))
    with pytest.raises(ValueError, match="between 0 and 100"):
        _validate_state((1, 101, 3))


def test_model_service_requires_training_then_predicts_and_compares():
    service = ModelService()
    request = StepRequest(state=[55, 60, 25], action="WATER", memory=[])
    with pytest.raises(RuntimeError, match="Train the demo model"):
        service.step(request)
    metrics = service.train(epochs=1)
    assert metrics["status"] == "trained"
    result = service.step(request)
    assert len(result["predicted_state"]) == 3
    assert len(result["actual_state"]) == 3
    assert len(result["absolute_error"]) == 3
    assert result["mean_absolute_error"] >= 0
