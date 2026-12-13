import pytest

from nexus_core.data_pipeline import prepare_experience_splits
from nexus_core.experience import Experience


def _records(episode_count=20):
    records = []
    for episode in range(episode_count):
        for step in range(3):
            value = 20.0 + episode + step
            records.append(Experience(
                previous_state=(value, 40, 50),
                action="WAIT",
                predicted_state=(value, 40, 50),
                observed_state=(value + 1, 40, 50),
                episode_id=f"episode-{episode}",
            ))
    return records


def test_split_is_episode_disjoint_and_preserves_within_episode_order():
    result = prepare_experience_splits(_records(), seed=13)
    assert result.training_episode_ids.isdisjoint(result.validation_episode_ids)
    assert result.training_episode_ids.isdisjoint(result.test_episode_ids)
    assert result.validation_episode_ids.isdisjoint(result.test_episode_ids)
    assert len(result.training_episode_ids | result.validation_episode_ids | result.test_episode_ids) == 20

    for partition in (result.training, result.validation, result.test):
        seen = []
        for item in partition:
            if not seen or seen[-1] != item.episode_id:
                assert item.episode_id not in seen
                seen.append(item.episode_id)
        for episode_id in seen:
            rows = [item for item in partition if item.episode_id == episode_id]
            assert len(rows) == 3


def test_split_is_deterministic_for_same_seed():
    first = prepare_experience_splits(_records(), seed=21)
    second = prepare_experience_splits(_records(), seed=21)
    assert first.training_episode_ids == second.training_episode_ids
    assert first.validation_episode_ids == second.validation_episode_ids
    assert first.test_episode_ids == second.test_episode_ids


def test_unverified_records_are_excluded_and_counted():
    records = _records(5)
    item = records[0]
    records[0] = Experience(
        previous_state=item.previous_state,
        action=item.action,
        predicted_state=item.predicted_state,
        observed_state=item.observed_state,
        verified=False,
        episode_id=item.episode_id,
    )
    result = prepare_experience_splits(records)
    assert result.excluded_unverified == 1
    assert result.verified_examples == len(records) - 1
    assert all(item.verified for partition in (result.training, result.validation, result.test) for item in partition)


def test_split_rejects_too_few_episodes_and_bad_fractions():
    with pytest.raises(ValueError, match="three verified episodes"):
        prepare_experience_splits(_records(2))
    with pytest.raises(ValueError, match="sum to 1"):
        prepare_experience_splits(_records(), train_fraction=0.6, validation_fraction=0.2, test_fraction=0.1)
