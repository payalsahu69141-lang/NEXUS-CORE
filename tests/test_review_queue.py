import pytest

from nexus_core.eam import ReviewSignals
from nexus_core.experience import Experience
from nexus_core.review_queue import EAMReviewQueue


def _experience(action):
    return Experience(
        previous_state=(50, 50, 10),
        action=action,
        predicted_state=(50, 50, 10),
        observed_state=(51, 50, 10),
    )


def _signals(priority):
    return ReviewSignals(
        prediction_error=priority,
        novelty=priority,
        evidence_conflict=0.0,
        priority=priority,
    )


def test_queue_returns_highest_priority_first():
    queue = EAMReviewQueue()
    queue.add(_experience("WAIT"), _signals(0.2))
    queue.add(_experience("WATER"), _signals(0.8))
    assert queue.pop_next().experience.action == "WATER"
    assert queue.pop_next().experience.action == "WAIT"
    assert queue.pop_next() is None


def test_equal_priority_uses_fifo_order():
    queue = EAMReviewQueue()
    queue.add(_experience("WAIT"), _signals(0.5))
    queue.add(_experience("WATER"), _signals(0.5))
    assert queue.pop_next().experience.action == "WAIT"


def test_full_queue_replaces_only_lower_priority_item():
    queue = EAMReviewQueue(capacity=1)
    assert queue.add(_experience("WAIT"), _signals(0.4))
    assert not queue.add(_experience("LESS_LIGHT"), _signals(0.4))
    assert queue.add(_experience("WATER"), _signals(0.9))
    assert queue.pop_next().experience.action == "WATER"


def test_queue_rejects_invalid_signal_values():
    queue = EAMReviewQueue()
    with pytest.raises(ValueError, match="finite values"):
        queue.add(_experience("WAIT"), ReviewSignals(0.0, 0.0, 0.0, float("nan")))


def test_queue_capacity_must_be_positive():
    with pytest.raises(ValueError):
        EAMReviewQueue(capacity=0)
