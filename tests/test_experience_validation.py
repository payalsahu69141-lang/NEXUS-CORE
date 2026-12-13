import math

import pytest

from nexus_core.experience import Experience


def _experience(**overrides):
    values = {
        "previous_state": (50, 60, 10),
        "action": "WAIT",
        "predicted_state": (50, 60, 10),
        "observed_state": (51, 60, 10),
    }
    values.update(overrides)
    return Experience(**values)


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_state_rejects_non_finite_values(bad_value):
    with pytest.raises(ValueError):
        _experience(previous_state=(bad_value, 60, 10))


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_context_rejects_non_finite_values(bad_value):
    with pytest.raises(ValueError, match="context values must be finite"):
        _experience(context=(bad_value,))
