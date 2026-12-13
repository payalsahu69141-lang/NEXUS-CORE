import pytest

torch = pytest.importorskip("torch")

from nexus_core.engine import UELCore
from nexus_core.model import UELTransitionModel
from nexus_core.world_model import UELWorldModel


def _world(max_horizon=4):
    return UELWorldModel(UELCore(UELTransitionModel()), max_horizon=max_horizon)


def test_rollout_chains_each_prediction_into_next_step():
    world = _world()
    result = world.rollout((50, 60, 10), ("WATER", "WAIT"))
    assert len(result.steps) == 2
    assert result.steps[0].previous_state == (50.0, 60.0, 10.0)
    assert result.steps[1].previous_state == result.steps[0].predicted_state
    assert result.final_state == result.steps[-1].predicted_state


def test_rollout_empty_actions_returns_initial_state():
    result = _world().rollout((50, 60, 10), ())
    assert result.steps == ()
    assert result.final_state == (50.0, 60.0, 10.0)


def test_rollout_enforces_horizon_and_state_dimensions():
    world = _world(max_horizon=1)
    with pytest.raises(ValueError, match="max_horizon"):
        world.rollout((50, 60, 10), ("WAIT", "WATER"))
    with pytest.raises(ValueError, match="initial_state"):
        world.rollout((50, 60), ("WAIT",))


def test_counterfactual_scenarios_share_initial_state_and_are_named():
    world = _world()
    results = world.compare_scenarios(
        (50, 60, 10),
        {"water": ("WATER",), "wait": ("WAIT",)},
    )
    assert [item.name for item in results] == ["water", "wait"]
    assert all(item.rollout.initial_state == (50.0, 60.0, 10.0) for item in results)
    assert results[0].rollout.steps[0].previous_state == results[1].rollout.steps[0].previous_state


def test_rollout_does_not_change_model_parameters():
    world = _world()
    before = {name: value.detach().clone() for name, value in world.core.model.state_dict().items()}
    world.rollout((50, 60, 10), ("WATER", "WAIT"))
    for name, value in world.core.model.state_dict().items():
        assert torch.equal(value, before[name])


def test_counterfactual_requires_two_scenarios():
    with pytest.raises(ValueError, match="at least two"):
        _world().compare_scenarios((50, 60, 10), {"only": ("WAIT",)})
