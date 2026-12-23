"""Compare native T10 meal timing with the shared environment."""

import numpy as np
import pytest

from src.controllers.basal_bolus import BasalBolusController
from src.env import BGEnv
from src.t10 import MealTrainingEnv
from src.training import Schedule, build_agent


def test_native_meals_and_pump_match_shared_environment() -> None:
    """Use one full native day, including midnight and split meals."""
    patient = "adult#002"
    agent = build_agent(patient, 0, Schedule())
    base = agent.training_env
    env = MealTrainingEnv(base)
    env.reset()
    reference = BGEnv(patient, base.seeds["scenario"], None, announce_meals=True)
    _, info = reference.reset()
    controller = BasalBolusController()
    controller.reset(info["patient_params"])
    total = 0.0
    for _ in range(288):
        carbs = info["meal_carbs_announced"]
        total += carbs
        bolus = controller.meal_bolus(carbs, info["cgm"])
        _, _, _, _, info = reference.step(max(0.0, bolus))
        env.step(np.array([-0.1]))
        assert base.env.time == info["time"]
        assert base.env.CHO_hist[-1] * 5 == pytest.approx(carbs)
        assert base.env.insulin_hist[-1] * 5 == pytest.approx(info["insulin"])
    assert total > 0
