import pytest

from nexus_core.consolidation import consolidate_experiences
from nexus_core.experience import Experience


def _record(episode, index, delta, *, verified=True, state=(20.0, 30.0, 40.0)):
    before = tuple(state)
    after = (before[0] + delta, before[1], before[2])
    return Experience(
        previous_state=before, action="WAIT", predicted_state=before,
        observed_state=after, source="test", verified=verified,
        episode_id=episode, timestamp=f"{episode}-{index}",
    )


def test_consolidation_groups_verified_records_and_preserves_provenance():
    records = [
        _record("ep-1", 1, 5.0),
        _record("ep-2", 1, 5.0),
        _record("ep-3", 1, 5.0),
        _record("ep-4", 1, 7.0, verified=False),
    ]
    report = consolidate_experiences(records, min_support=3, min_episodes=2)
    assert report.accepted_records == 3
    assert report.excluded_unverified == 1
    assert len(report.patterns) == 1
    pattern = report.patterns[0]
    assert pattern.action == "WAIT"
    assert pattern.mean_residual == (5.0, 0.0, 0.0)
    assert pattern.sample_count == 3
    assert pattern.episode_count == 3
    assert pattern.source_episode_ids == ("ep-1", "ep-2", "ep-3")
    assert 0.0 < pattern.confidence_score <= 1.0


def test_consolidation_rejects_low_episode_support():
    records = [_record("same-episode", i, 2.0) for i in range(4)]
    report = consolidate_experiences(records, min_support=3, min_episodes=2)
    assert report.patterns == ()
    assert report.excluded_low_support == 1


def test_consolidation_separates_action_and_state_buckets():
    records = [
        _record("a1", 1, 1.0),
        _record("a2", 1, 1.0),
        _record("b1", 1, 1.0, state=(80.0, 30.0, 40.0)),
        _record("b2", 1, 1.0, state=(80.0, 30.0, 40.0)),
    ]
    report = consolidate_experiences(records, min_support=2, min_episodes=2)
    assert len(report.patterns) == 2
    assert report.patterns[0].state_bucket != report.patterns[1].state_bucket


@pytest.mark.parametrize(
    "kwargs",
    [{"min_support": 0}, {"min_episodes": 0}, {"bucket_width": 0},
     {"bucket_width": float("inf")}],
)
def test_consolidation_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        consolidate_experiences([], **kwargs)


def test_consolidation_rejects_non_experience_records():
    with pytest.raises(TypeError):
        consolidate_experiences(["not-an-experience"])
