import pytest

from nexus_core.eam import score_experience
from nexus_core.experience import Experience
from nexus_core.memory import EpisodicMemory


def make_experience(observed=(40, 60, 12), predicted=(35, 60, 10)):
    return Experience(
        previous_state=(50, 60, 10),
        action="WATER",
        predicted_state=predicted,
        observed_state=observed,
    )


def test_experience_residual_keeps_prediction_and_observation_distinct():
    record = make_experience()
    assert record.residual == (5.0, 0.0, 2.0)


def test_memory_is_bounded_and_returns_recent_records():
    memory = EpisodicMemory(capacity=2)
    records = [make_experience(observed=(i, 50, 10)) for i in (10, 20, 30)]
    memory.extend(records)
    assert len(memory) == 2
    assert memory.retrieve_recent(1)[0] == records[-1]
    assert memory.summarize(2).retrieved_count == 2


def test_eam_priority_is_bounded_and_conflict_is_explicit():
    result = score_experience(make_experience(), evidence_conflict=0.5)
    assert 0.0 <= result.priority <= 1.0
    assert result.evidence_conflict == 0.5


def test_eam_rejects_invalid_conflict():
    with pytest.raises(ValueError):
        score_experience(make_experience(), evidence_conflict=1.5)
