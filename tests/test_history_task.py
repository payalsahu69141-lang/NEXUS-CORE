import pytest

from nexus_core.history_task import generate_history_task_data


def _episodes(records):
    grouped = []
    current = []
    for item in records:
        if current and item.episode_id != current[0].episode_id:
            grouped.append(current)
            current = []
        current.append(item)
    if current:
        grouped.append(current)
    return grouped


def test_history_task_splits_are_deterministic_and_episode_disjoint():
    first = generate_history_task_data(
        train_episodes=8, validation_episodes=3, test_episodes=3,
        steps_per_episode=4, seed=11,
    )
    second = generate_history_task_data(
        train_episodes=8, validation_episodes=3, test_episodes=3,
        steps_per_episode=4, seed=11,
    )
    assert first == second
    train_ids = {x.episode_id for x in first.train}
    validation_ids = {x.episode_id for x in first.validation}
    test_ids = {x.episode_id for x in first.test}
    assert not train_ids & validation_ids
    assert not train_ids & test_ids
    assert not validation_ids & test_ids


def test_same_current_state_and_action_have_history_dependent_targets():
    data = generate_history_task_data(
        train_episodes=40, validation_episodes=4, test_episodes=4,
        steps_per_episode=3, seed=12,
    )
    second_steps = [episode[1] for episode in _episodes(data.train)]
    assert {item.observed_state[2] for item in second_steps} == {20.0, 80.0}
    assert all(item.previous_state == (20.0, 50.0, 40.0)
               or item.previous_state == (80.0, 50.0, 40.0)
               for item in second_steps)
    assert all(item.action == "WAIT" for item in second_steps)


@pytest.mark.parametrize("steps", [0, 1])
def test_history_task_requires_at_least_two_steps(steps):
    with pytest.raises(ValueError):
        generate_history_task_data(
            train_episodes=1, validation_episodes=1, test_episodes=1,
            steps_per_episode=steps,
        )
