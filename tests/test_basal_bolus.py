"""Verify the T04 basal-bolus baseline against D004 and the released code."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bgp.simglucose.controller.basal_bolus_ctrller import ManualBBController

from src.controllers.basal_bolus import BasalBolusController
from src.env import BGEnv
from src.meals import meal_scenario
from src.seeds import seed_block


SAMPLE_MINUTES = 5
# Released settings in bgp/manual_bb.py (D004).
TARGET = 140.0
LOW_LIMIT = 140.0
COOLDOWN = 180
PATIENTS = [
    f"{group}#{number:03d}"
    for group in ("child", "adolescent", "adult")
    for number in range(1, 11)
]


def patient_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the pinned patient and clinician parameter tables."""
    root = Path(os.environ["RL4BG_ROOT"])
    vpatient = pd.read_csv(
        root / "bgp/simglucose/params/vpatient_params.csv"
    ).set_index("Name")
    quest = pd.read_csv(
        root / "bgp/simglucose/params/Quest2.csv"
    ).set_index("Name")
    return vpatient, quest


def patient_parameters(patient: str) -> dict[str, float]:
    """Build the shared patient_params contract from the pinned tables."""
    vpatient, quest = patient_tables()
    return {
        "basal": float(
            vpatient.loc[patient, "BW"] * vpatient.loc[patient, "u2ss"] / 6000.0
        ),
        "TDI": float(quest.loc[patient, "TDI"]),
        "body_weight": float(vpatient.loc[patient, "BW"]),
        "age_group": patient.split("#")[0],
        "CR": float(quest.loc[patient, "CR"]),
        "CF": float(quest.loc[patient, "CF"]),
    }


def reference_bolus(
    carbs: float, glucose: float, cr: float, cf: float, correct: bool
) -> float:
    """Calculate the D004 bolus in units, independently of upstream."""
    if carbs <= 0:
        return 0.0
    bolus = carbs / cr
    if glucose < LOW_LIMIT:
        bolus -= (LOW_LIMIT - glucose) / cf
    if correct and glucose > TARGET:
        bolus += (glucose - TARGET) / cf
    return bolus


def ready_controller(patient: str) -> BasalBolusController:
    """Return a controller reset for one patient."""
    controller = BasalBolusController()
    controller.reset(patient_parameters(patient))
    return controller


@pytest.mark.parametrize("patient", PATIENTS)
def test_parameters_follow_d004(patient: str) -> None:
    """Use Quest2 CR and CF, the 140 target and the 180-minute cooldown."""
    params = patient_parameters(patient)
    controller = ready_controller(patient)
    released = controller.controller
    assert released.cr == params["CR"]
    assert released.cf == params["CF"]
    assert released.basal == params["basal"]
    assert released.target == TARGET
    assert released.low_lim == LOW_LIMIT
    assert released.cooldown == COOLDOWN
    assert released.sample_rate == SAMPLE_MINUTES
    assert released.use_cf is True
    assert released.use_bol is True
    assert released.corrected is True


@pytest.mark.parametrize("patient", ["child#001", "adolescent#002", "adult#001"])
def test_no_meal_delivers_basal_only(patient: str) -> None:
    """Deliver the five-minute basal dose whenever nothing is announced."""
    params = patient_parameters(patient)
    controller = ready_controller(patient)
    expected = params["basal"] * SAMPLE_MINUTES
    obs = np.zeros((48, 2))
    for glucose in (60.0, 100.0, 140.0, 250.0, 400.0):
        info = {"cgm": glucose, "meal_carbs_announced": 0.0}
        assert controller.act(obs, info) == pytest.approx(expected)


def test_meal_bolus_matches_carbohydrate_ratio() -> None:
    """Add carbs/CR to the basal dose at an announced meal in range."""
    params = patient_parameters("adult#001")
    controller = ready_controller("adult#001")
    carbs = 50.0
    dose = controller.act(
        np.zeros((48, 2)), {"cgm": TARGET, "meal_carbs_announced": carbs}
    )
    expected = params["basal"] * SAMPLE_MINUTES + carbs / params["CR"]
    assert dose == pytest.approx(expected)
    assert dose > params["basal"] * SAMPLE_MINUTES


def test_hyperglycemic_correction_uses_correction_factor() -> None:
    """Add (glucose - target)/CF once the cooldown has elapsed."""
    params = patient_parameters("adult#001")
    controller = ready_controller("adult#001")
    carbs, glucose = 40.0, 220.0
    dose = controller.act(
        np.zeros((48, 2)), {"cgm": glucose, "meal_carbs_announced": carbs}
    )
    expected = (
        params["basal"] * SAMPLE_MINUTES
        + reference_bolus(carbs, glucose, params["CR"], params["CF"], True)
    )
    assert dose == pytest.approx(expected)


def test_correction_applied_once_per_cooldown() -> None:
    """Correct a meal only once within the released 180-minute cooldown."""
    params = patient_parameters("adult#001")
    controller = ready_controller("adult#001")
    obs = np.zeros((48, 2))
    carbs, glucose = 30.0, 260.0
    basal = params["basal"] * SAMPLE_MINUTES
    corrected = basal + reference_bolus(
        carbs, glucose, params["CR"], params["CF"], True
    )
    uncorrected = basal + reference_bolus(
        carbs, glucose, params["CR"], params["CF"], False
    )
    meal = {"cgm": glucose, "meal_carbs_announced": carbs}
    assert controller.act(obs, meal) == pytest.approx(corrected)
    # The released counter restarts at the correcting step and advances by the
    # sample rate on every call, so 36 further steps stay inside the cooldown.
    for _ in range(35):
        controller.act(obs, {"cgm": glucose, "meal_carbs_announced": 0.0})
    assert controller.act(obs, meal) == pytest.approx(uncorrected)
    assert controller.act(obs, meal) == pytest.approx(corrected)


def test_hypoglycemic_reduction_and_nonnegative_dose() -> None:
    """Reduce the bolus below the low limit and never return a negative dose."""
    params = patient_parameters("child#001")
    controller = ready_controller("child#001")
    obs = np.zeros((48, 2))
    carbs, glucose = 10.0, 90.0
    reduced = reference_bolus(
        carbs, glucose, params["CR"], params["CF"], True
    )
    assert reduced < carbs / params["CR"]
    dose = controller.act(
        obs, {"cgm": glucose, "meal_carbs_announced": carbs}
    )
    assert dose == pytest.approx(
        max(0.0, params["basal"] * SAMPLE_MINUTES + reduced)
    )
    floored = controller.act(
        obs, {"cgm": 10.0, "meal_carbs_announced": 1.0}
    )
    assert floored == 0.0


def test_meal_bolus_is_reusable_without_basal() -> None:
    """Expose the signed bolus that PID-MA and RL-MA add to their own action."""
    params = patient_parameters("adult#003")
    basal = params["basal"] * SAMPLE_MINUTES
    carbs, glucose = 45.0, 200.0
    reused = ready_controller("adult#003").meal_bolus(carbs, glucose)
    combined = ready_controller("adult#003").act(
        np.zeros((48, 2)), {"cgm": glucose, "meal_carbs_announced": carbs}
    )
    assert reused == pytest.approx(
        reference_bolus(carbs, glucose, params["CR"], params["CF"], True)
    )
    assert combined == pytest.approx(basal + reused)
    assert ready_controller("adult#003").meal_bolus(0.0, glucose) == 0.0
    negative = ready_controller("adult#003").meal_bolus(1.0, 40.0)
    assert negative < 0.0


def test_reset_clears_cooldown_state() -> None:
    """Restore the released initial cooldown so the next meal is corrected."""
    params = patient_parameters("adult#001")
    controller = ready_controller("adult#001")
    obs = np.zeros((48, 2))
    meal = {"cgm": 250.0, "meal_carbs_announced": 20.0}
    first = controller.act(obs, meal)
    assert controller.act(obs, meal) < first
    controller.reset(patient_parameters("adult#001"))
    assert controller.act(obs, meal) == pytest.approx(first)


def test_requires_reset_before_use() -> None:
    """Refuse to act before a patient has been selected."""
    controller = BasalBolusController()
    with pytest.raises(RuntimeError):
        controller.act(np.zeros((48, 2)), {"cgm": 120.0,
                                           "meal_carbs_announced": 0.0})
    with pytest.raises(RuntimeError):
        controller.meal_bolus(10.0, 120.0)


@pytest.mark.parametrize(
    "params",
    [
        {"basal": 0.0, "CR": 10.0, "CF": 30.0},
        {"basal": 0.02, "CR": 0.0, "CF": 30.0},
        {"basal": 0.02, "CR": 10.0, "CF": -1.0},
        {"basal": float("nan"), "CR": 10.0, "CF": 30.0},
    ],
)
def test_rejects_invalid_patient_parameters(params: dict[str, float]) -> None:
    """Reject nonpositive or non-finite clinician parameters."""
    controller = BasalBolusController()
    with pytest.raises(ValueError):
        controller.reset(params)


@pytest.mark.parametrize(
    ("carbs", "glucose"),
    [(-1.0, 120.0), (float("nan"), 120.0), (10.0, 0.0), (10.0, float("inf"))],
)
def test_rejects_invalid_observations(carbs: float, glucose: float) -> None:
    """Reject negative carbohydrates and non-physical glucose readings."""
    controller = ready_controller("adult#001")
    with pytest.raises(ValueError):
        controller.meal_bolus(carbs, glucose)


def test_matches_released_controller_on_a_simulated_day() -> None:
    """Reproduce the released controller's doses on a seeded rollout."""
    patient = "adult#001"
    seed = seed_block("test", patient, 0).seed_at(0)
    env = BGEnv(
        patient,
        seed,
        meal_generator=meal_scenario(patient, seed),
        announce_meals=True,
    )
    env.set_reward_mode("evaluation")
    obs, info = env.reset()
    params = info["patient_params"]
    controller = BasalBolusController()
    controller.reset(params)
    released = ManualBBController(
        target=TARGET, cr=params["CR"], cf=params["CF"], basal=params["basal"],
        sample_rate=SAMPLE_MINUTES, use_cf=True, use_bol=True,
        cooldown=COOLDOWN, corrected=True, use_low_lim=True, low_lim=LOW_LIMIT,
    )
    announced = 0.0
    for _ in range(288):
        dose = controller.act(obs, info)
        action = released.manual_bb_policy(
            carbs=info["meal_carbs_announced"], glucose=info["cgm"]
        )
        expected = (action.basal + action.bolus) * SAMPLE_MINUTES
        assert dose == pytest.approx(max(0.0, expected))
        assert dose >= 0.0
        announced += info["meal_carbs_announced"]
        obs, _, _, _, info = env.step(dose)
    assert announced > 0.0
