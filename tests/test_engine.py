import pytest

torch = pytest.importorskip("torch")

from nexus_core.engine import UELCore
from nexus_core.model import UELTransitionModel


def test_predict_then_observe_records_and_scores_experience():
    core = UELCore(UELTransitionModel())
    prediction = core.predict((50, 60, 10), "WATER")
    result = core.observe(prediction, (62, 60, 10.5))
    assert result.memory_size == 1
    assert result.experience.observed_state == (62.0, 60.0, 10.5)
    assert 0.0 <= result.review.priority <= 1.0


def test_memory_influences_next_prediction_input_without_auto_training():
    model = UELTransitionModel()
    core = UELCore(model)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    first = core.predict((50, 60, 10), "WAIT")
    core.observe(first, (45, 60, 10.1))
    second = core.predict((50, 60, 10), "WAIT")
    assert second.predicted_state != first.predicted_state
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_engine_rejects_context_dimension_mismatch():
    core = UELCore(UELTransitionModel(context_dim=2))
    with pytest.raises(ValueError):
        core.predict((50, 60, 10), "WAIT")



def test_unverified_experience_is_stored_but_excluded_from_memory_summary():
    from nexus_core.experience import Experience
    from nexus_core.memory import EpisodicMemory

    memory = EpisodicMemory()
    record = Experience(
        previous_state=(50, 60, 10),
        action="WAIT",
        predicted_state=(50, 60, 10),
        observed_state=(80, 90, 20),
        verified=False,
    )
    memory.add(record)
    summary = memory.summarize()
    assert summary.retrieved_count == 0
    assert summary.state_mean == (0.0, 0.0, 0.0)
