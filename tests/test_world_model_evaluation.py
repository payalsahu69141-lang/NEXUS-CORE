import pytest

torch = pytest.importorskip("torch")

from nexus_core.engine import UELCore
from nexus_core.experience import Experience
from nexus_core.model import UELTransitionModel
from nexus_core.world_model import UELWorldModel
from nexus_core.world_model_evaluation import evaluate_world_model_rollouts


def _episode(episode_id="heldout-a", *, verified=True):
    states = ((50, 60, 10), (48, 60, 10), (45, 60, 10))
    actions = ("WAIT", "WATER")
    return tuple(
        Experience(
            previous_state=states[index],
            action=actions[index],
            predicted_state=states[index + 1],
            observed_state=states[index + 1],
            episode_id=episode_id,
            verified=verified,
        )
        for index in range(2)
    )


def _world(max_horizon=3):
    return UELWorldModel(UELCore(UELTransitionModel()), max_horizon=max_horizon)


def test_evaluation_reports_metrics_for_each_open_loop_horizon():
    report = evaluate_world_model_rollouts(
        _world(), (_episode("a"), _episode("b")), max_horizon=2
    )
    assert report.episode_count == 2
    assert report.prediction_count == 4
    assert report.max_evaluated_horizon == 2
    assert [item.horizon for item in report.horizon_metrics] == [1, 2]
    assert all(item.examples == 2 for item in report.horizon_metrics)
    assert all(item.state_mse >= 0 and item.state_mae >= 0
               for item in report.horizon_metrics)


def test_evaluation_rejects_unverified_records():
    with pytest.raises(ValueError, match="verified"):
        evaluate_world_model_rollouts(_world(), (_episode(verified=False),))


def test_evaluation_rejects_non_contiguous_episode():
    episode = list(_episode())
    episode[1] = Experience(
        previous_state=(1, 2, 3),
        action="WAIT",
        predicted_state=(2, 3, 4),
        observed_state=(2, 3, 4),
        episode_id="heldout-a",
    )
    with pytest.raises(ValueError, match="contiguous"):
        evaluate_world_model_rollouts(_world(), (episode,))


def test_evaluation_rejects_mixed_episode_ids_and_duplicate_ids():
    first = _episode("a")
    mixed = (first[0], Experience(
        previous_state=first[1].previous_state,
        action=first[1].action,
        predicted_state=first[1].predicted_state,
        observed_state=first[1].observed_state,
        episode_id="other",
    ))
    with pytest.raises(ValueError, match="exactly one"):
        evaluate_world_model_rollouts(_world(), (mixed,))
    with pytest.raises(ValueError, match="unique"):
        evaluate_world_model_rollouts(_world(), (first, first))


def test_evaluation_rejects_context_changes_and_invalid_horizon():
    first = _episode()
    changed = (first[0], Experience(
        previous_state=first[1].previous_state,
        action=first[1].action,
        predicted_state=first[1].predicted_state,
        observed_state=first[1].observed_state,
        context=(1.0,),
        episode_id="heldout-a",
    ))
    with pytest.raises(ValueError, match="context"):
        evaluate_world_model_rollouts(_world(), (changed,))
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_world_model_rollouts(_world(), (first,), max_horizon=0)
