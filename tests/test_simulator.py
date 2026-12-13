import pytest

from nexus_core.simulator import Action, State, step


def test_wait_applies_passive_moisture_decay_and_preserves_light():
    before = State(moisture=50, light=60, growth=10)
    after = step(before, Action.WAIT)
    assert after.moisture == pytest.approx(42)
    assert after.light == pytest.approx(60)
    assert after.growth >= before.growth


def test_water_increases_moisture_relative_to_wait():
    before = State(moisture=50, light=60, growth=10)
    watered = step(before, Action.WATER)
    waiting = step(before, Action.WAIT)
    assert watered.moisture > waiting.moisture


def test_light_actions_are_bounded():
    bright = step(State(50, 95, 10), Action.MORE_LIGHT)
    dim = step(State(50, 5, 10), Action.LESS_LIGHT)
    assert bright.light == 100
    assert dim.light == 0


def test_state_rejects_values_outside_bounds():
    with pytest.raises(ValueError):
        State(moisture=101, light=50, growth=0)
