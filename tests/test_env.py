"""Verify the T01 adapter against the pinned simulator and shared contract."""

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bgp.rl.reward_functions import magni_reward
from bgp.simglucose.analysis.risk import magni_risk_index
from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv
from bgp.simglucose.simulation.scenario import CustomScenario

from src.env import BGEnv


def fixed_meals(carbs: float = 0.0) -> CustomScenario:
    """Return a deterministic schedule compatible with the bundled simulator."""
    return CustomScenario(datetime(2018, 1, 1), [(0, carbs), (8, carbs)])


@pytest.mark.parametrize(
    "patient", [
        f"{group}#{number:03d}"
        for group in ("child", "adolescent", "adult")
        for number in range(1, 11)
    ]
)
def test_all_patients_expose_history_and_parameters(patient: str) -> None:
    """Load each patient with the agreed history and physical parameters."""
    env = BGEnv(patient, 12, fixed_meals())
    obs, info = env.reset()
    assert obs.shape == (48, 2)
    assert np.isfinite(obs).all()
    assert info["raw_obs"].shape == (96,)
    np.testing.assert_array_equal(obs[:, 0], info["raw_obs"][:48])
    np.testing.assert_allclose(obs[:, 1], info["raw_obs"][48:] * 5)
    params = info["patient_params"]
    assert params["basal"] > 0
    assert params["TDI"] > 0
    assert params["body_weight"] > 0
    assert params["age_group"] == patient.split("#")[0]
    quest = pd.read_csv(
        Path(os.environ["RL4BG_ROOT"]) / "bgp/simglucose/params/Quest2.csv"
    ).set_index("Name")
    assert params["TDI"] == quest.loc[patient, "TDI"]
    next_obs, reward, terminated, truncated, next_info = env.step(0.0)
    assert next_obs.shape == (48, 2)
    assert reward == pytest.approx(-magni_risk_index([next_info["bg"]]))
    assert isinstance(terminated, bool)
    assert truncated is False
    assert next_info["time"] - info["time"] == timedelta(minutes=5)


def test_dose_conversion_matches_unscaled_upstream() -> None:
    """Convert dose to rate once and preserve the initialized raw history."""
    env = BGEnv("adult#001", 42, None)
    obs, info = env.reset()
    upstream = DeepSACT1DEnv(
        reward_fun=magni_reward,
        source_dir=str(Path(os.environ["RL4BG_ROOT"]).resolve()),
        patient_name="adult#001",
        seeds={"numpy": 42, "sensor": 42, "scenario": 42},
        n_hours=4, hist_init=True, bw_meals=True, harrison_benedict=True,
        meal_duration=5, action_cap=None, action_scale=1,
    )
    np.testing.assert_array_equal(info["raw_obs"], upstream.reset())
    dose = 0.15
    raw_next, reference_reward, reference_done, _ = upstream.step(dose / 5)
    next_obs, reward, terminated, _, next_info = env.step(dose)
    np.testing.assert_array_equal(next_info["raw_obs"], raw_next)
    np.testing.assert_array_equal(next_obs[:-1], obs[1:])
    assert next_info["insulin"] == pytest.approx(upstream.env.insulin_hist[-1] * 5)
    assert next_obs[-1, 1] == pytest.approx(next_info["insulin"])
    assert reward == reference_reward
    assert terminated == reference_done


def test_reset_and_seed_reproducibility() -> None:
    """Replay meals and sensor noise exactly, including after an explicit reset."""
    env = BGEnv("adult#001", 123, None)

    def trajectory(environment: BGEnv) -> np.ndarray:
        """Collect a short trajectory with the bundled stochastic meals."""
        environment.reset()
        rows = []
        for _ in range(24):
            obs, reward, _, _, info = environment.step(0.05)
            rows.append([info["bg"], info["cgm"], info["carbs"], reward])
            assert np.isfinite(obs).all()
        return np.asarray(rows)

    first = trajectory(env)
    np.testing.assert_array_equal(first, trajectory(env))
    np.testing.assert_array_equal(first, trajectory(BGEnv("adult#001", 123, None)))
    other = trajectory(BGEnv("adult#001", 124, None))
    assert not np.array_equal(first[:, 1], other[:, 1])
    schedules = []
    for seed in (123, 124):
        sample = BGEnv("adult#001", seed, None)
        sample.reset()
        scenario = sample.upstream.env.scenario
        scenario.get_action(sample.upstream.env.time)
        schedules.append(scenario.scenario)
    assert schedules[0] != schedules[1]


def test_announcements_match_next_step_without_changing_meals() -> None:
    """Expose upcoming grams only when requested, without consuming the plan."""
    scenario = fixed_meals(30.0)
    announced = BGEnv("adult#001", 9, scenario, announce_meals=True)
    silent = BGEnv("adult#001", 9, scenario)
    _, start = announced.reset()
    _, hidden = silent.reset()
    assert start["meal_carbs_announced"] == 30.0
    assert hidden["meal_carbs_announced"] == 0.0
    first, _, _, _, info = announced.step(0.0)
    second, _, _, _, other_info = silent.step(0.0)
    np.testing.assert_array_equal(first, second)
    assert info["carbs"] == other_info["carbs"] == 30.0
    assert info["meal_carbs_announced"] == 0.0
    assert scenario.start_time == datetime(2018, 1, 1)


def test_oracle_observation_preserves_raw_policy_history() -> None:
    """Return the true 13-state vector while retaining the 96-value history."""
    env = BGEnv("adolescent#002", 7, fixed_meals(), oracle_state=True)
    obs, info = env.reset()
    assert obs.shape == (13,)
    np.testing.assert_array_equal(obs, env.upstream.env.patient.state)
    assert info["raw_obs"].shape == (96,)
    obs, _, _, _, _ = env.step(0.0)
    np.testing.assert_array_equal(obs, env.upstream.env.patient.state)


def test_huge_dose_termination_and_reward_modes() -> None:
    """Keep terminal penalties, evaluation continuation and transfer separate."""
    envs = [BGEnv("adult#001", 3, fixed_meals()) for _ in range(3)]
    for env, mode in zip(envs, ("training", "evaluation", "transfer")):
        env.set_reward_mode(mode)
        env.reset()
    terminated = False
    for _ in range(288):
        transitions = [env.step(1000.0) for env in envs]
        info = transitions[0][4]
        risk = magni_risk_index([info["bg"]])
        terminated = transitions[0][2]
        for transition in transitions[1:]:
            assert transition[4]["bg"] == info["bg"]
            assert transition[2] == terminated
        assert transitions[0][1] == pytest.approx(-risk - 100000 * terminated)
        assert transitions[1][1] == pytest.approx(-risk)
        assert transitions[2][1] == pytest.approx(-risk + 100)
        if terminated:
            break
    assert terminated
    assert info["bg"] < 10
    _, _, _, truncated, next_info = envs[1].step(1000.0)
    assert truncated is False
    assert next_info["time"] == info["time"] + timedelta(minutes=5)


def test_one_day_no_meals_basal_and_zero_insulin() -> None:
    """Exercise the required adult basal-only and zero-insulin sanity cases."""
    basal = BGEnv("adult#001", 0, fixed_meals())
    zero = BGEnv("adult#001", 0, fixed_meals())
    _, info = basal.reset()
    zero.reset()
    dose = info["patient_params"]["basal"] * 5
    for _ in range(288):
        _, _, _, _, basal_info = basal.step(dose)
        _, _, _, _, zero_info = zero.step(0.0)
    assert 70 <= basal_info["bg"] <= 180
    assert zero_info["bg"] > 350
    assert zero_info["bg"] > basal_info["bg"]


@pytest.mark.parametrize("dose", [-1.0, float("nan"), float("inf")])
def test_invalid_doses_are_rejected(dose: float) -> None:
    """Reject nonphysical requests before advancing the simulator."""
    env = BGEnv("adult#001", 0, fixed_meals())
    _, info = env.reset()
    with pytest.raises(ValueError):
        env.step(dose)
    assert env.upstream.env.time == info["time"]


@pytest.mark.parametrize("seed", [-1, True, 1.5, 2**32 - 1])
def test_invalid_seeds_are_rejected(seed: object) -> None:
    """Reserve room for the bundled sensor's extra reset increment."""
    with pytest.raises(ValueError):
        BGEnv("adult#001", seed, None)


def test_invalid_patient_and_reward_mode_are_rejected() -> None:
    """Fail explicitly for unsupported configuration values."""
    with pytest.raises(ValueError):
        BGEnv("adult#011", 0, None)
    env = BGEnv("adult#001", 0, None)
    with pytest.raises(ValueError):
        env.set_reward_mode("unknown")
