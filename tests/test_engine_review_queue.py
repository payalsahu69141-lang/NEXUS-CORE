import pytest

torch = pytest.importorskip("torch")

from nexus_core.engine import UELCore
from nexus_core.model import UELTransitionModel


def test_observe_adds_experience_to_eam_review_queue_without_training():
    model = UELTransitionModel()
    core = UELCore(model)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    prediction = core.predict((50, 60, 10), "WATER")
    result = core.observe(prediction, (62, 60, 10.5), evidence_conflict=0.2)
    assert result.review_queue_size == 1
    assert result.review_queued is True
    queued = core.review_queue.peek_next()
    assert queued is not None
    assert queued.experience == result.experience
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_observe_reports_when_bounded_review_queue_rejects_lower_priority_item():
    from nexus_core.review_queue import EAMReviewQueue

    queue = EAMReviewQueue(capacity=1)
    core = UELCore(UELTransitionModel(), review_queue=queue)
    assert core.review_queue is queue
    prediction = core.predict((50, 60, 10), "WAIT")
    first_result = core.observe(prediction, (50, 60, 10))
    second_result = core.observe(prediction, (50, 60, 10))
    assert first_result.review_queued is True
    assert second_result.review_queued is False
    assert second_result.review_queue_size == 1


def test_core_preserves_explicitly_supplied_empty_memory():
    from nexus_core.memory import EpisodicMemory

    memory = EpisodicMemory(capacity=7)
    core = UELCore(UELTransitionModel(), memory=memory)
    assert core.memory is memory
