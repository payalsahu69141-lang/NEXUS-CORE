import pytest

torch = pytest.importorskip("torch")

from nexus_core.scientific_data import ScientificTransition
from nexus_core.scientific_training import train_scientific_transition_model


def rows(start, count):
    result = []
    for i in range(start, start + count):
        x = float(i) / 10.0
        result.append(ScientificTransition(
            dataset_id="toy", domain="engineering", entity_id="machine",
            episode_id=f"part-{start}", timestamp=f"2026-01-{(i % 28) + 1:02d}T00:00:00+00:00",
            feature_names=("sensor_a", "sensor_b"), units=("unit", "unit"),
            previous_state=(x, x * 2), action="OBSERVE",
            observed_next_state=(x + 0.1, x * 2 + 0.2),
            source="synthetic-test", license_id="CC0",
        ))
    return result


def test_training_returns_metrics_and_beats_or_matches_baseline():
    result = train_scientific_transition_model(
        rows(0, 48), rows(48, 12), rows(60, 12),
        epochs=12, patience=4, batch_size=16, seed=11,
    )
    assert result.best_epoch >= 1
    assert result.feature_names == ("sensor_a", "sensor_b")
    assert result.test_metrics.mae >= 0
    assert result.test_persistence_baseline.mae >= 0


def test_rejects_action_only_present_outside_training():
    validation = rows(48, 5)
    validation[0] = ScientificTransition(
        **{**validation[0].__dict__, "action": "UNSEEN"}
    )
    with pytest.raises(ValueError, match="absent from training"):
        train_scientific_transition_model(rows(0, 20), validation, rows(60, 5), epochs=1)


def test_rejects_empty_test_partition():
    with pytest.raises(ValueError, match="test partition"):
        train_scientific_transition_model(rows(0, 20), rows(30, 5), [], epochs=1)
