"""Protect the approved episode-relative alignment of supplied meal plans."""

from datetime import datetime, timedelta

import numpy as np

from bgp.simglucose.simulation.scenario import CustomScenario
from bgp.simglucose.simulation.scenario_gen import RandomBalancedScenario

from src.env import BGEnv


def test_later_meal_and_reset_preserve_relative_timing() -> None:
    """Shift every meal consistently, including a plan with an explicit date."""
    origin = datetime(2020, 6, 1)
    scenario = CustomScenario(origin, [(origin + timedelta(minutes=5), 12.0)])
    env = BGEnv("adult#001", 21, scenario, announce_meals=True)
    _, initial = env.reset()
    assert initial["meal_carbs_announced"] == 0.0
    _, _, _, _, first = env.step(0.0)
    assert first["carbs"] == 0.0
    assert first["meal_carbs_announced"] == 12.0
    obs, reward, _, _, second = env.step(0.0)
    assert second["carbs"] == 12.0
    assert second["time"] == initial["time"] + timedelta(minutes=10)
    env.reset()
    env.step(0.0)
    replay_obs, replay_reward, _, _, replay = env.step(0.0)
    np.testing.assert_array_equal(obs, replay_obs)
    assert reward == replay_reward
    assert second["carbs"] == replay["carbs"]
    assert scenario.start_time == origin
    assert scenario.scenario == [(origin + timedelta(minutes=5), 12.0)]


def test_stochastic_plan_is_seeded_without_announcement_side_effects() -> None:
    """Keep injected stochastic meals reproducible and independent of preview."""
    scenario = RandomBalancedScenario(
        bw=70, start_time=datetime(2018, 1, 1), seed=999,
        kind="adult", harrison_benedict=True, meal_duration=5,
    )
    announced = BGEnv("adult#001", 22, scenario, announce_meals=True)
    silent = BGEnv("adult#001", 22, scenario)
    announced.reset()
    silent.reset()
    for _ in range(12):
        left = announced.step(0.1)
        right = silent.step(0.1)
        np.testing.assert_array_equal(left[0], right[0])
        assert left[4]["carbs"] == right[4]["carbs"]
    assert scenario.seed == 999
