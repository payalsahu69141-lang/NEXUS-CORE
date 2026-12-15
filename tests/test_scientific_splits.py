from nexus_core.scientific_data import ScientificObservation
from nexus_core.scientific_splits import split_observations_chronologically, TrainOnlyStandardizer


def obs(i, verified=True):
    return ScientificObservation(
        dataset_id="d", record_id=str(i), entity_id="sensor", episode_id="run",
        domain="engineering", timestamp=f"2026-01-0{i+1}T00:00:00+00:00",
        features={"x":float(i)}, units={"x":"m"}, source="s", license_id="CC-BY-4.0",
        verified=verified,
    )


def test_chronological_split_is_disjoint_and_ordered():
    rows = [obs(i) for i in range(6)]
    splits = split_observations_chronologically(
        rows, training_end="2026-01-03T00:00:00+00:00",
        validation_end="2026-01-05T00:00:00+00:00",
    )
    assert [r.record_id for r in splits.training] == ["0","1"]
    assert [r.record_id for r in splits.validation] == ["2","3"]
    assert [r.record_id for r in splits.test] == ["4","5"]


def test_scaler_fits_training_values_only():
    scaler = TrainOnlyStandardizer.fit(((0.0,), (2.0,)))
    assert scaler.mean == (1.0,)
    assert scaler.transform(((1.0,), (100.0,))) == ((0.0,), (99.0,))


def test_unverified_observation_is_retained_as_split_barrier():
    rows = [obs(0), obs(1, verified=False), obs(2)]
    splits = split_observations_chronologically(
        rows, training_end="2026-01-04T00:00:00+00:00",
        validation_end="2026-01-05T00:00:00+00:00",
    )
    assert len(splits.training) == 3
    assert not splits.training[1].verified



def test_same_timestamp_for_independent_entities_is_allowed():
    first = obs(0)
    second = ScientificObservation(
        dataset_id="d", record_id="other", entity_id="another-sensor",
        episode_id="run", domain="engineering",
        timestamp=first.timestamp, features={"x": 2.0}, units={"x": "m"},
        source="s", license_id="CC-BY-4.0", verified=True,
    )
    splits = split_observations_chronologically(
        [first, second], training_end="2026-01-02T00:00:00+00:00",
        validation_end="2026-01-03T00:00:00+00:00",
    )
    assert len(splits.training) == 2


def test_duplicate_timestamp_within_same_stream_is_rejected():
    rows = [obs(0), obs(0)]
    try:
        split_observations_chronologically(
            rows, training_end="2026-01-02T00:00:00+00:00",
            validation_end="2026-01-03T00:00:00+00:00",
        )
    except ValueError as exc:
        assert "within dataset/entity/episode stream" in str(exc)
    else:
        raise AssertionError("expected duplicate timestamp rejection")


def test_naive_observation_timestamp_is_rejected():
    row = ScientificObservation(
        dataset_id="d", record_id="naive", entity_id="sensor", episode_id="run",
        domain="engineering", timestamp="2026-01-01T00:00:00",
        features={"x": 1.0}, units={"x": "m"}, source="s",
        license_id="CC-BY-4.0", verified=True,
    )
    try:
        split_observations_chronologically(
            [row], training_end="2026-01-02T00:00:00+00:00",
            validation_end="2026-01-03T00:00:00+00:00",
        )
    except ValueError as exc:
        assert "timezone-aware" in str(exc)
    else:
        raise AssertionError("expected naive timestamp rejection")
