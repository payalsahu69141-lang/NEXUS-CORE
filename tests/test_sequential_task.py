from nexus_core.sequential_task import generate_sequential_task_data


def test_sequential_data_is_deterministic_and_episode_disjoint():
    first = generate_sequential_task_data(
        train_episodes=4, test_episodes=2, steps_per_episode=3, seed=9
    )
    second = generate_sequential_task_data(
        train_episodes=4, test_episodes=2, steps_per_episode=3, seed=9
    )
    assert first == second
    splits = (
        first.task_a_train, first.task_a_test,
        first.task_b_train, first.task_b_test,
    )
    ids = [{item.episode_id for item in split} for split in splits]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            assert not ids[i] & ids[j]
    assert all(10 <= item.previous_state[0] <= 30 for item in first.task_a_train)
    assert all(70 <= item.previous_state[0] <= 90 for item in first.task_b_train)
