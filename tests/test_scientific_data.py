from nexus_core.scientific_data import (
    ScientificObservation,
    build_scientific_transitions,
)


def record(record_id, timestamp, value, *, episode="ep-1", verified=True, unit="m/s"):
    return ScientificObservation(
        dataset_id="public-demo",
        record_id=record_id,
        entity_id="sensor-001",
        episode_id=episode,
        domain="engineering",
        timestamp=timestamp,
        features={"velocity": value, "temperature": 20.0 + value},
        units={"velocity": unit, "temperature": "degC"},
        source="https://example.org/dataset",
        license_id="CC-BY-4.0",
        verified=verified,
        action="LOAD_CHANGE",
    )


def test_builds_explicitly_ordered_episode_local_transitions():
    rows = [
        record("b", "2026-01-01T01:00:00+00:00", 3.0),
        record("a", "2026-01-01T00:00:00+00:00", 2.0),
        record("c", "2026-01-01T02:00:00+00:00", 5.0, episode="ep-2"),
    ]
    transitions = build_scientific_transitions(rows, feature_names=("velocity", "temperature"))
    assert len(transitions) == 1
    assert transitions[0].previous_state == (2.0, 22.0)
    assert transitions[0].observed_next_state == (3.0, 23.0)
    assert transitions[0].units == ("m/s", "degC")


def test_unverified_records_are_excluded_by_default():
    rows = [
        record("a", "2026-01-01T00:00:00+00:00", 2.0),
        record("b", "2026-01-01T01:00:00+00:00", 3.0, verified=False),
        record("c", "2026-01-01T02:00:00+00:00", 4.0),
    ]
    assert build_scientific_transitions(rows, feature_names=("velocity",)) == []


def test_rejects_timezone_free_timestamps():
    try:
        record("a", "2026-01-01T00:00:00", 2.0)
    except ValueError as exc:
        assert "timezone" in str(exc)
    else:
        raise AssertionError("expected timezone validation")


def test_rejects_inconsistent_units_within_episode():
    rows = [
        record("a", "2026-01-01T00:00:00+00:00", 2.0),
        record("b", "2026-01-01T01:00:00+00:00", 3.0, unit="km/h"),
    ]
    try:
        build_scientific_transitions(rows, feature_names=("velocity",))
    except ValueError as exc:
        assert "inconsistent unit" in str(exc)
    else:
        raise AssertionError("expected unit validation")



def test_rejects_same_instant_with_different_timezone_offsets():
    rows = [
        record("a", "2026-01-01T00:00:00+00:00", 2.0),
        record("b", "2026-01-01T01:00:00+01:00", 3.0),
    ]
    try:
        build_scientific_transitions(rows, feature_names=("velocity",))
    except ValueError as exc:
        assert "duplicate timestamp" in str(exc)
    else:
        raise AssertionError("expected equivalent instants to be rejected")


def test_gap_aware_transitions_skip_outage_boundaries():
    rows = [
        record("a", "2026-01-01T00:00:00+00:00", 1.0),
        record("b", "2026-01-01T00:00:10+00:00", 2.0),
        record("c", "2026-01-01T01:00:00+00:00", 3.0),
        record("d", "2026-01-01T01:00:10+00:00", 4.0),
    ]
    transitions = build_scientific_transitions(
        rows, feature_names=("velocity",), max_gap_seconds=30.0
    )
    assert len(transitions) == 2
    assert transitions[0].previous_state == (1.0,)
    assert transitions[0].observed_next_state == (2.0,)
    assert transitions[1].previous_state == (3.0,)
    assert transitions[1].observed_next_state == (4.0,)


def test_gap_aware_transition_threshold_must_be_positive_and_finite():
    import pytest
    for threshold in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="max_gap_seconds"):
            build_scientific_transitions(
                [record("a", "2026-01-01T00:00:00+00:00", 1.0)],
                feature_names=("velocity",),
                max_gap_seconds=threshold,
            )
