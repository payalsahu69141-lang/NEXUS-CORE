from nexus_core.scientific_data import ScientificTransition
from nexus_core.scientific_splits import TrainOnlyStandardizer, split_scientific_transitions


def transition(episode, index):
    return ScientificTransition(
        dataset_id="d", domain="engineering", entity_id=f"sensor-{episode}",
        episode_id=episode, timestamp=f"2026-01-01T0{index}:00:00+00:00",
        feature_names=("x",), units=("m",), previous_state=(float(index),),
        action="OBSERVE", observed_next_state=(float(index + 1),),
        source="public-source", license_id="CC-BY-4.0",
    )


def test_episode_groups_do_not_cross_splits():
    rows = [transition(f"ep-{i}", j) for i in range(6) for j in range(2)]
    splits = split_scientific_transitions(rows, seed=13)
    sets = [splits.training_episodes, splits.validation_episodes, splits.test_episodes]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(map(len, (splits.training, splits.validation, splits.test))) == len(rows)


def test_standardizer_uses_only_passed_training_values():
    scaler = TrainOnlyStandardizer.fit(((0.0, 10.0), (2.0, 14.0)))
    assert scaler.mean == (1.0, 12.0)
    transformed = scaler.transform(((1.0, 12.0), (100.0, 100.0)))
    assert transformed[0] == (0.0, 0.0)
    assert transformed[1][0] > 0


def test_standardizer_rejects_non_finite_training_data():
    try:
        TrainOnlyStandardizer.fit(((1.0,), (float("nan"),)))
    except ValueError as exc:
        assert "finite" in str(exc)
    else:
        raise AssertionError("expected non-finite value rejection")
