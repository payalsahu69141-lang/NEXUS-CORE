import pytest

torch = pytest.importorskip("torch")

from nexus_core.experience import Experience
from nexus_core.model import UELTransitionModel
from nexus_core.training import evaluate_model, train_model


def records():
    return [
        Experience(
            previous_state=(50, 60, 10),
            action="WATER",
            predicted_state=(0, 0, 0),
            observed_state=(62, 60, 10.5),
        ),
        Experience(
            previous_state=(40, 70, 8),
            action="WAIT",
            predicted_state=(0, 0, 0),
            observed_state=(33, 70, 8.2),
        ),
    ]


def test_model_output_shape_and_bounds():
    model = UELTransitionModel()
    state = torch.tensor([[0.5, 0.6, 0.1]])
    action = model.encode_actions(["WATER"])
    prediction = model(state, action)
    assert prediction.shape == (1, 3)
    assert torch.all(prediction >= 0) and torch.all(prediction <= 1)


def test_training_returns_finite_epoch_losses():
    model = UELTransitionModel()
    history = train_model(model, records(), epochs=2, batch_size=2)
    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(value)) for value in history)
    assert evaluate_model(model, records()) >= 0



def test_training_rejects_unverified_experience():
    unverified = records()[0]
    from dataclasses import replace
    model = UELTransitionModel()
    with pytest.raises(ValueError, match="verified"):
        train_model(model, [replace(unverified, verified=False)], epochs=1)
