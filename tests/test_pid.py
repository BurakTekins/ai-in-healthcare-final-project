"""Compare the T05 controllers with released signed-error PID behavior."""

import numpy as np
import pytest

from bgp.rl.pid import PID

from src.controllers.basal_bolus import BasalBolusController


PARAMS = {"basal": 0.02, "CR": 10.0, "CF": 50.0}
GAINS = (-1e-4, -1e-6, -1e-3)
OBS = np.zeros((48, 2))


def test_pid_state_matches_released_signed_errors() -> None:
    """Preserve signed derivatives, cumulative errors and five-minute doses."""
    from src.controllers.pid import PIDController

    controller = PIDController(*GAINS)
    controller.reset(PARAMS)
    reference = PID(140, *GAINS, basal=PARAMS["basal"])
    assert controller.pid.integral == controller.pid.previous_error == 0
    for glucose in (180.0, 160.0, 90.0, 200.0, 140.0):
        expected = max(0.0, reference.step(glucose) * 5)
        actual = controller.act(OBS, {"cgm": glucose})
        assert actual == pytest.approx(expected)
        assert controller.pid.integral == reference.integral
        assert controller.pid.previous_error == reference.previous_error
    controller.reset(PARAMS)
    assert controller.pid.integral == controller.pid.previous_error == 0
    assert controller.act(OBS, {"cgm": 180.0}) == pytest.approx(
        max(0.0, PID(140, *GAINS, basal=0.02).step(180.0) * 5)
    )


def test_pid_at_target_delivers_only_one_basal_dose() -> None:
    """Read current CGM from info and retain the patient's physical basal."""
    from src.controllers.pid import PIDController

    controller = PIDController(*GAINS)
    controller.reset(PARAMS)
    assert controller.act(OBS, {"cgm": 140.0}) == pytest.approx(0.1)


def test_pid_ma_reuses_signed_t04_bolus_and_cooldown() -> None:
    """Combine the raw PID action with the unchanged stateful T04 helper."""
    from src.controllers.pid import PIDMAController

    controller = PIDMAController(*GAINS)
    controller.reset(PARAMS)
    reference = PID(140, *GAINS, basal=PARAMS["basal"])
    bolus = BasalBolusController()
    bolus.reset(PARAMS)
    for step in range(40):
        carbs = 20.0 if step in (0, 1, 36, 37, 39) else 0.0
        glucose = 180.0 if step % 2 == 0 else 90.0
        expected = max(
            0.0, reference.step(glucose) * 5
            + bolus.meal_bolus(carbs, glucose)
        )
        actual = controller.act(OBS, {
            "cgm": glucose, "meal_carbs_announced": carbs,
        })
        assert actual == pytest.approx(expected)
    controller.reset(PARAMS)
    assert controller.pid.integral == controller.pid.previous_error == 0
    expected = PID(140, *GAINS, basal=0.02).step(180.0) * 5 + 2.8
    assert controller.act(OBS, {
        "cgm": 180.0, "meal_carbs_announced": 20.0,
    }) == pytest.approx(max(0.0, expected))


def test_pid_ma_clamps_only_after_combining_signed_actions() -> None:
    """A negative PID action offsets the bolus instead of being clipped early."""
    from src.controllers.pid import PIDMAController

    controller = PIDMAController(-0.001, 0.0, 0.0)
    controller.reset(PARAMS)
    # PID dose is -0.1 U; meal bolus after low-limit reduction is 1.2 U.
    assert controller.act(OBS, {
        "cgm": 100.0, "meal_carbs_announced": 20.0,
    }) == pytest.approx(1.1)


@pytest.mark.parametrize("name", ["PIDController", "PIDMAController"])
def test_controller_requires_reset(name: str) -> None:
    """Reject action selection before patient initialization."""
    from src.controllers import pid

    controller = getattr(pid, name)(*GAINS)
    with pytest.raises(RuntimeError, match="reset"):
        controller.act(OBS, {"cgm": 140.0, "meal_carbs_announced": 0.0})


@pytest.mark.parametrize("bad", [1e-4, float("nan"), float("inf")])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_invalid_gain_signs_and_values_are_rejected(
    bad: float, axis: int,
) -> None:
    """Prevent sign reversal or nonfinite PID coefficients."""
    from src.controllers.pid import PIDController

    gains = list(GAINS)
    gains[axis] = bad
    with pytest.raises(ValueError):
        PIDController(*gains)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_cgm_does_not_advance_pid_state(bad: float) -> None:
    """Do not corrupt controller history on invalid measurements."""
    from src.controllers.pid import PIDController

    controller = PIDController(*GAINS)
    controller.reset(PARAMS)
    with pytest.raises(ValueError):
        controller.act(OBS, {"cgm": bad})
    assert controller.pid.integral == controller.pid.previous_error == 0


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_invalid_announcements_do_not_advance_pid_state(bad: float) -> None:
    """Validate the announcement before either stateful component advances."""
    from src.controllers.pid import PIDMAController

    controller = PIDMAController(*GAINS)
    controller.reset(PARAMS)
    with pytest.raises(ValueError):
        controller.act(OBS, {"cgm": 180.0, "meal_carbs_announced": bad})
    assert controller.pid.integral == controller.pid.previous_error == 0


@pytest.mark.parametrize("name", ["PIDController", "PIDMAController"])
def test_controller_runs_one_day_against_released_components(name: str) -> None:
    """Match physical actions on a real T02/T01 trajectory without tuning."""
    from src.controllers import pid
    from src.env import BGEnv
    from src.meals import meal_scenario
    from src.seeds import seed_block

    seed = seed_block("validation", "adult#001", 0).seed_at(0)
    use_meals = name == "PIDMAController"
    env = BGEnv("adult#001", seed, meal_scenario("adult#001", seed),
                announce_meals=use_meals)
    env.set_reward_mode("evaluation")
    obs, info = env.reset()
    controller = getattr(pid, name)(*GAINS)
    controller.reset(info["patient_params"])
    reference = PID(140, *GAINS, basal=info["patient_params"]["basal"])
    bolus = BasalBolusController()
    bolus.reset(info["patient_params"])
    for _ in range(288):
        expected = reference.step(info["cgm"]) * 5
        if use_meals:
            expected += bolus.meal_bolus(
                info["meal_carbs_announced"], info["cgm"]
            )
        dose = controller.act(obs, info)
        assert dose == pytest.approx(max(0.0, expected))
        obs, reward, _, _, info = env.step(dose)
        assert np.isfinite(obs).all()
        assert np.isfinite(reward)
