"""Protect validation-only T05 selection and the approved refinement rule."""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.seeds import seed_block


GAINS = (-1e-4, -1e-6, -1e-3)


def small_search(rounds: int = 1) -> dict[str, Any]:
    """Use a tiny synthetic grid for selection tests, not experiments."""
    return {
        "rounds": rounds, "validation_rollouts": 3, "days": 1,
        "initial_grid": {"kp": [-1e-5, -1e-4],
                         "ki": [-1e-6], "kd": [-1e-3]},
        "refinement_points": 5,
        "initial_log10_half_width": 1.0, "log10_width_divisor": 2.0,
    }


def test_validation_seeds_reserve_the_sensor_increment() -> None:
    """Use disjoint base/sensor pairs inside each validation block."""
    from src.pid_tuning import validation_seeds

    used = set()
    for patient in ("child#001", "adolescent#001", "adult#001"):
        for repeat in range(3):
            block = seed_block("validation", patient, repeat)
            seeds = validation_seeds(patient, repeat, 3)
            assert seeds == [block.start + 2 * index for index in range(3)]
            for seed in seeds:
                assert block.start <= seed < seed + 1 <= block.end
                assert not {seed, seed + 1} & used
                used.update((seed, seed + 1))


@pytest.mark.parametrize("count", [0, -1, True, 1.5, 5556])
def test_invalid_or_exhausting_seed_counts_are_rejected(count: object) -> None:
    """Never wrap into another patient's block or reuse the sensor seed."""
    from src.pid_tuning import validation_seeds

    with pytest.raises(ValueError):
        validation_seeds("adult#001", 0, count)


def test_refinement_is_negative_logarithmic_and_narrows() -> None:
    """Include the best gain exactly and halve log half-width each round."""
    from src.pid_tuning import refine_grid

    for refinement in (0, 1):
        grid = refine_grid(GAINS, refinement, small_search())
        width = 1 / 2**refinement
        for axis, center in zip(("kp", "ki", "kd"), GAINS):
            points = np.asarray(grid[axis])
            assert len(points) == 5
            assert np.isfinite(points).all() and (points < 0).all()
            assert points[2] == center
            np.testing.assert_allclose(
                np.diff(np.log10(-points)), np.full(4, 2 * width / 4)
            )
            assert points[0] == pytest.approx(center / 10**width)
            assert points[-1] == pytest.approx(center * 10**width)


def test_search_minimizes_median_instead_of_mean(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Prefer risks [0, 0, 100] over [1, 1, 1] and never use test scenarios."""
    from src import pid_tuning

    seeds = pid_tuning.validation_seeds("adult#001", 0, 3)
    calls = []

    def fake_rollout(
        method: str, patient: str, repeat: int,
        gains: tuple[float, float, float], seed: int, days: int,
    ) -> dict[str, float | int]:
        calls.append((method, patient, repeat, seed, days))
        risks = [0.0, 0.0, 100.0] if gains[0] == -1e-5 else [1.0] * 3
        return {"mean_risk": risks[seeds.index(seed)], "sensor_seed": seed + 1}

    monkeypatch.setattr(pid_tuning, "_validation_rollout", fake_rollout)
    result = pid_tuning.search_gains(
        "pid", "adult#001", output_dir=tmp_path / "run",
        settings=small_search(),
    )
    assert result["kp"] == -1e-5
    assert result["validation_median_risk"] == 0.0
    assert [call[3] for call in calls] == seeds * 2
    assert len(list(csv.DictReader(
        (tmp_path / "run/rollouts.csv").open()
    ))) == 6


def test_refinement_reuses_validation_seeds_and_stable_ties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain the first best candidate and the same scenarios in every round."""
    from src import pid_tuning

    calls = []

    def fake_rollout(
        method: str, patient: str, repeat: int,
        gains: tuple[float, float, float], seed: int, days: int,
    ) -> dict[str, float | int]:
        calls.append((gains, seed))
        return {"mean_risk": 1.0, "sensor_seed": seed + 1}

    monkeypatch.setattr(pid_tuning, "_validation_rollout", fake_rollout)
    result = pid_tuning.search_gains(
        "pid_ma", "child#001", settings=small_search(rounds=2),
    )
    assert (result["kp"], result["ki"], result["kd"]) == (
        -1e-5, -1e-6, -1e-3
    )
    seeds = pid_tuning.validation_seeds("child#001", 0, 3)
    assert len(calls) == (2 + 125) * 3
    assert [seed for _, seed in calls] == seeds * (2 + 125)


def test_failed_search_retains_partial_rollouts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Keep completed validation records and explicit failure status."""
    from src import pid_tuning

    calls = []

    def fail_second_rollout(
        method: str, patient: str, repeat: int,
        gains: tuple[float, float, float], seed: int, days: int,
    ) -> dict[str, float | int]:
        calls.append(seed)
        if len(calls) == 2:
            raise RuntimeError("synthetic failure")
        return {"mean_risk": 1.0, "sensor_seed": seed + 1}

    monkeypatch.setattr(pid_tuning, "_validation_rollout", fail_second_rollout)
    directory = tmp_path / "failed_run"
    with pytest.raises(RuntimeError, match="synthetic failure"):
        pid_tuning.search_gains(
            "pid", "adult#001", output_dir=directory,
            settings=small_search(),
        )
    record = json.loads((directory / "run.json").read_text())
    assert record["status"] == "failed"
    assert "synthetic failure" in record["error"]
    assert len(list(csv.DictReader((directory / "rollouts.csv").open()))) == 1


def test_test_seed_is_rejected_before_environment_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent both test-range leakage and validation seeds of other patients."""
    from src import pid_tuning

    def forbidden_environment(*args: object, **kwargs: object) -> None:
        raise AssertionError("An invalid seed reached the simulator")

    monkeypatch.setattr(pid_tuning, "BGEnv", forbidden_environment)
    block = seed_block("validation", "adult#001", 0)
    for seed in (2000000, block.start - 1, block.end):
        with pytest.raises(ValueError):
            pid_tuning._validation_rollout(
                "pid", "adult#001", 0, GAINS, seed, 1,
            )


def test_validation_rollout_uses_bg_and_completes_terminal_horizon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measure true BG risk across all steps, ignoring terminal flags/rewards."""
    from src import pid_tuning
    from src.metrics import rollout_metrics

    instances = []

    class SyntheticEnvironment:
        """Unit-test environment; these readings are not experiment results."""

        def __init__(self, patient: str, seed: int, meal_generator: object,
                     announce_meals: bool) -> None:
            self.seed = seed
            self.steps = 0
            self.announced = announce_meals
            self.mode = None
            instances.append(self)

        def set_reward_mode(self, mode: str) -> None:
            self.mode = mode

        def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
            return np.zeros((48, 2)), {
                "patient_params": {"basal": 0.02, "CR": 10, "CF": 50},
                "cgm": 140, "meal_carbs_announced": 0,
                "seeds": {"numpy": self.seed, "scenario": self.seed,
                          "sensor": self.seed + 1},
            }

        def step(self, dose: float) -> tuple:
            self.steps += 1
            return np.zeros((48, 2)), -100000, True, False, {
                "bg": 100.0 if self.steps % 2 else 200.0,
                "cgm": 140, "meal_carbs_announced": 0,
            }

    monkeypatch.setattr(pid_tuning, "BGEnv", SyntheticEnvironment)
    monkeypatch.setattr(pid_tuning, "meal_scenario", lambda *args: None)
    seed = pid_tuning.validation_seeds("adult#001", 0, 1)[0]
    result = pid_tuning._validation_rollout(
        "pid_ma", "adult#001", 0, GAINS, seed, 1,
    )
    expected = rollout_metrics([100.0, 200.0] * 144)
    assert instances[0].steps == 288
    assert instances[0].announced is True
    assert instances[0].mode == "evaluation"
    assert result["mean_risk"] == expected["mean_risk"]


def test_paper_comparison_uses_the_correct_method_table() -> None:
    """Compare coefficients, not results, against Tables 4 and 5."""
    from src.pid_tuning import compare_with_paper

    pid = compare_with_paper("pid", "adult#001", GAINS)
    ma = compare_with_paper("pid_ma", "adult#001", GAINS)
    assert pid[0]["paper_gain"] == -1.58e-4
    assert ma[0]["paper_gain"] == -1.07e-7
    assert pid[0]["ratio"] == pytest.approx(GAINS[0] / -1.58e-4)


def test_plan_does_not_run_simulation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Make a plain CLI invocation reviewable before any full grid run."""
    from scripts import tune_pid

    monkeypatch.setattr("sys.argv", [
        "tune_pid", "--method", "pid", "--patient", "adult#001",
    ])
    tune_pid.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "plan_only"
    assert plan["round_candidates"] == [27, 125, 125]
    assert plan["validation_rollouts"] == 3
    assert plan["days"] == 10
