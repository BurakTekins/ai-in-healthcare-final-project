"""Validate the bundled meal generator against the paper's Algorithm 1."""

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bgp.simglucose.simulation.scenario import Scenario

from src.env import BGEnv
from src.meals import meal_scenario


DAYS = 1000
# Released age (years) and height (cm) assumptions for each weight band (D007).
ASSUMED_AGE_AND_HEIGHT = {
    "child#001": (10, 138.4),
    "adolescent#001": (18, 175.7),
    "adult#001": (45, 177.0),
}
PATIENTS = list(ASSUMED_AGE_AND_HEIGHT)
# Algorithm 1 order: breakfast, snack, lunch, snack, dinner, snack.
OCCURRENCE = np.array([0.95, 0.3, 0.95, 0.3, 0.95, 0.3])
AMOUNT_SHARE = np.array([0.250, 0.035, 0.295, 0.035, 0.352, 0.035])
MAIN_WINDOWS = [(300, 540), (600, 840), (960, 1200)]
SNACK_WINDOWS = [(540, 600), (840, 960), (1200, 1380)]
FIXED_WINDOWS = [(300, 600), (600, 960), (960, 1320)]


def mean_amounts(patient: str) -> np.ndarray:
    """Calculate Algorithm 1 mean slot sizes independently of upstream."""
    path = (
        Path(os.environ["RL4BG_ROOT"])
        / "bgp/simglucose/params/vpatient_params.csv"
    )
    weight = pd.read_csv(path).set_index("Name").loc[patient, "BW"]
    age, height = ASSUMED_AGE_AND_HEIGHT[patient]
    bmr = 66.5 + 13.75 * weight + 5.003 * height - 6.755 * age
    return AMOUNT_SHARE * (bmr * 0.45 / 4) * 1.2


def daily_plans(
    scenario: Scenario, days: int
) -> list[tuple[list[float], list[float]]]:
    """Collect daily meal minutes and grams through midnight queries."""
    plans = []
    for day in range(days):
        scenario.get_action(scenario.start_time + timedelta(days=day))
        meals = scenario.scenario["meal"]
        plans.append((list(meals["time"]), list(meals["amount"])))
    return plans


@pytest.mark.parametrize("patient", PATIENTS)
def test_mean_daily_carbs_match_formula(patient: str) -> None:
    """Match the expected intake, including skipped meals, within 5%."""
    plans = daily_plans(meal_scenario(patient, 0), DAYS)
    simulated = np.mean([sum(amounts) for _, amounts in plans])
    expected = float(OCCURRENCE @ mean_amounts(patient))
    assert simulated == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize("patient", PATIENTS)
def test_times_and_occurrence_match_algorithm(patient: str) -> None:
    """Keep meals in their windows and near their occurrence rates."""
    plans = daily_plans(meal_scenario(patient, 1), DAYS)
    # Snacks average 14% of breakfast, so this cleanly separates the two.
    snack_limit = 0.3 * mean_amounts(patient)[0]
    main_count = snack_count = 0
    for times, amounts in plans:
        assert len(times) == len(amounts) <= 6
        assert times == sorted(times)
        for minute, grams in zip(times, amounts):
            assert grams >= 0
            is_snack = grams < snack_limit
            windows = SNACK_WINDOWS if is_snack else MAIN_WINDOWS
            assert any(low <= minute <= high for low, high in windows)
            snack_count += is_snack
            main_count += not is_snack
    assert main_count / (3 * DAYS) == pytest.approx(0.95, abs=0.03)
    assert snack_count / (3 * DAYS) == pytest.approx(0.3, abs=0.04)


@pytest.mark.parametrize("time_std_hours", [None, 0.1])
def test_seed_controls_meals(time_std_hours: float | None) -> None:
    """Replay identical meals for one seed and vary them across seeds."""
    first = daily_plans(meal_scenario("adult#001", 5, time_std_hours), 10)
    again = daily_plans(meal_scenario("adult#001", 5, time_std_hours), 10)
    other = daily_plans(meal_scenario("adult#001", 6, time_std_hours), 10)
    assert first == again
    assert first != other


def test_meal_grams_are_delivered_over_five_minutes() -> None:
    """Deliver each planned amount once across five one-minute queries."""
    scenario = meal_scenario("adult#001", 2, 0.1)
    start = scenario.start_time
    assert start.time() == datetime.min.time()
    grams = [
        scenario.get_action(start + timedelta(minutes=minute)).meal
        for minute in range(1440)
    ]
    assert np.count_nonzero(grams) == 3 * 5
    assert sum(grams) == pytest.approx(sum(scenario.scenario["meal"]["amount"]))


@pytest.mark.parametrize("patient", PATIENTS)
def test_environment_matches_released_generator(patient: str) -> None:
    """Reproduce the environment's default meals when supplied explicitly."""
    seed = 11
    released = BGEnv(patient, seed, None)
    supplied = BGEnv(patient, seed, meal_scenario(patient, seed))
    released.reset()
    supplied.reset()
    consumed = 0.0
    for _ in range(2 * 288):
        _, _, _, _, left = released.step(0.0)
        _, _, _, _, right = supplied.step(0.0)
        assert left["carbs"] == right["carbs"]
        assert left["bg"] == right["bg"]
        consumed += right["carbs"]
    assert consumed > 0


def test_low_variability_fixes_meals_and_reduces_timing_spread() -> None:
    """Use three constant meals with a controllable timing deviation."""
    tight = daily_plans(meal_scenario("adult#001", 3, 0.1), DAYS)
    loose = daily_plans(meal_scenario("adult#001", 3, 1.0), DAYS)
    expected = mean_amounts("adult#001")[[0, 2, 4]]
    for plans in (tight, loose):
        for times, amounts in plans:
            assert len(times) == 3
            assert amounts == plans[0][1]
            for minute, (low, high) in zip(times, FIXED_WINDOWS):
                assert low <= minute <= high
        np.testing.assert_allclose(plans[0][1], expected, rtol=0.05)
    tight_std = np.std([times for times, _ in tight], axis=0)
    loose_std = np.std([times for times, _ in loose], axis=0)
    np.testing.assert_allclose(tight_std, 6.0, rtol=0.15)
    assert (loose_std > 5 * tight_std).all()


@pytest.mark.parametrize("patient", ["adult#011", "adult", ""])
def test_unknown_patients_are_rejected(patient: str) -> None:
    """Reject names outside the simulated patient table."""
    with pytest.raises(ValueError):
        meal_scenario(patient, 0)


@pytest.mark.parametrize("seed", [-1, True, 1.5])
def test_invalid_seeds_are_rejected(seed: object) -> None:
    """Require the same nonnegative integer seeds as the environment."""
    with pytest.raises(ValueError):
        meal_scenario("adult#001", seed)


@pytest.mark.parametrize(
    "time_std_hours", [0.0, -1.0, float("nan"), float("inf")]
)
def test_invalid_timing_deviations_are_rejected(time_std_hours: float) -> None:
    """Require a finite, positive timing standard deviation."""
    with pytest.raises(ValueError):
        meal_scenario("adult#001", 0, time_std_hours)
