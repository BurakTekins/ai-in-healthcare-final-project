"""Check the T10 dose boundary and the stateful D004 correction."""

import numpy as np
import pytest
import torch

from src.agents.sac_gru import SACGRUController, build_networks
from src.controllers.rl_ma import RLMAController


PARAMS = {"basal": 0.01, "CR": 10.0, "CF": 40.0}
OBS = np.zeros((48, 2))
RAW = np.zeros(96)


def controller_for(action: float) -> RLMAController:
    """Build a deterministic SAC policy with a known squashed output."""
    policy, _, _ = build_networks((2, 48), 1)
    with torch.no_grad():
        policy.last_fc.weight.zero_()
        policy.last_fc.bias.fill_(float(np.arctanh(action)))
    controller = RLMAController(SACGRUController(policy))
    controller.reset(PARAMS)
    return controller


@pytest.mark.parametrize("action,carbs,cgm,expected", [
    (0.5, 0, 180, 1.08),
    (-0.5, 20, 140, 2.0),
    (0.5, 20, 180, 4.08),
    (0.5, 5, 100, 0.58),
    (0.0, 5, 100, 0.0),
])
def test_combined_dose(
    action: float, carbs: float, cgm: float, expected: float,
) -> None:
    """Add the signed T04 bolus once to the nonnegative T07 dose."""
    info = dict(raw_obs=RAW, meal_carbs_announced=carbs, cgm=cgm, carbs=90)
    assert controller_for(action).act(OBS, info) == pytest.approx(expected)


def test_cooldown_advances_once_per_step_and_resets() -> None:
    """Respect the strict 180-minute boundary, including nonmeal steps."""
    controller = controller_for(0.0)
    meal = dict(raw_obs=RAW, meal_carbs_announced=10, cgm=180)
    assert controller.act(OBS, meal) == pytest.approx(2.0)
    for _ in range(35):
        assert controller.act(OBS, dict(meal, meal_carbs_announced=0)) == 0
    assert controller.act(OBS, meal) == pytest.approx(1.0)
    assert controller.act(OBS, meal) == pytest.approx(2.0)
    controller.reset(PARAMS)
    assert controller.act(OBS, meal) == pytest.approx(2.0)
