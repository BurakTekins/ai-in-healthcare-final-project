"""Verify test-only rollouts, deterministic summaries and failure retention."""

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.metrics import rollout_metrics
from src.seeds import seed_block


class SyntheticTerminalEnvironment:
    """Synthetic fixtures for horizon/CSV checks, not physiological results."""

    instances: list[Any] = []

    def __init__(self, patient: str, seed: int, meal_generator: object,
                 announce_meals: bool = False) -> None:
        self.seed = seed
        self.steps = 0
        self.resets = 0
        self.announced = announce_meals
        self.mode = None
        self.instances.append(self)

    def set_reward_mode(self, mode: str) -> None:
        self.mode = mode

    def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
        self.resets += 1
        return np.zeros((48, 2)), {
            "cgm": 140.0, "bg": 999.0, "meal_carbs_announced": 0.0,
            "patient_params": {"basal": 0.02, "CR": 10.0, "CF": 50.0},
            "seeds": {"numpy": self.seed, "scenario": self.seed,
                      "sensor": self.seed + 1},
        }

    def step(self, dose: float) -> tuple:
        self.steps += 1
        return np.zeros((48, 2)), -7.0, True, False, {
            "cgm": 140.0, "bg": 2.0 if self.steps == 2 else 150.0,
            "meal_carbs_announced": 0.0,
            "insulin": 0.03, "carbs": 0.0,
            "time": datetime(2018, 1, 2) + timedelta(minutes=5 * self.steps),
        }


class FixedController:
    """Use a requested dose distinct from the fixture's delivered dose."""

    def reset(self, patient_params: dict[str, Any]) -> None:
        self.params = patient_params

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> float:
        return 0.5


class BrokenController(FixedController):
    """Fail after one step so partial output must survive."""

    def reset(self, patient_params: dict[str, Any]) -> None:
        self.calls = 0

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> float:
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("synthetic controller failure")
        return 0.5


@pytest.fixture
def synthetic_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace only this new test's simulator and meal factory."""
    from src import evaluation

    SyntheticTerminalEnvironment.instances = []
    monkeypatch.setattr(evaluation, "BGEnv", SyntheticTerminalEnvironment)
    monkeypatch.setattr(evaluation, "meal_scenario", lambda *args: None)


def test_test_seed_pairs_are_disjoint_and_bounded() -> None:
    """Match methods on reserved test scenarios without entering other blocks."""
    from src.evaluation import evaluation_seeds

    used = set()
    for patient in ("child#001", "adolescent#003", "adult#010"):
        for repeat in range(3):
            block = seed_block("test", patient, repeat)
            seeds = evaluation_seeds(patient, repeat, 100)
            assert seeds == [block.start + 2 * i for i in range(100)]
            for seed in seeds:
                assert block.start <= seed < seed + 1 <= block.end
                assert not {seed, seed + 1} & used
                used.update((seed, seed + 1))


@pytest.mark.parametrize("count", [0, -1, True, 1.5, 5556])
def test_invalid_test_seed_counts_are_rejected(count: object) -> None:
    """Prevent exhaustion and invalid rollout counts before simulation."""
    from src.evaluation import evaluation_seeds

    with pytest.raises(ValueError):
        evaluation_seeds("adult#001", 0, count)


def test_full_terminal_horizon_metrics_and_raw_schema(
    synthetic_env: None, tmp_path: Path,
) -> None:
    """Keep all 2,880 steps, exclude warmup and use delivered dose/true BG."""
    from src.evaluation import run_rollout

    path = tmp_path / "rollout.csv"
    result = run_rollout(
        FixedController(), "adult#001", 0, 0, 10, path,
    )
    env = SyntheticTerminalEnvironment.instances[-1]
    assert env.steps == 2880 and env.resets == 1
    assert env.mode == "evaluation"
    with path.open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == [
            "step", "time", "cgm", "bg", "insulin", "carbs", "reward"
        ]
        rows = list(reader)
    assert len(rows) == 2880
    assert rows[0]["step"] == "0" and rows[-1]["step"] == "2879"
    assert float(rows[0]["insulin"]) == 0.03
    assert float(rows[0]["reward"]) == -7.0
    glucose = [150.0, 2.0] + [150.0] * 2878
    assert result["summary"] == {"rollout_id": 0, **rollout_metrics(glucose)}
    assert result["summary"]["failure"] is True
    assert result["timing"]["steps"] == 2880
    assert result["timing"]["seconds"] >= 0


def test_repeat_evaluation_has_identical_metric_files(
    synthetic_env: None, tmp_path: Path,
) -> None:
    """Separate runtime measurements from reproducible summaries."""
    from src.evaluation import evaluate

    first = evaluate("bb", "adult#001", rollouts=3, days=1, workers=1,
                     output_root=tmp_path / "first")
    second = evaluate("bb", "adult#001", rollouts=3, days=1, workers=1,
                      output_root=tmp_path / "second")
    assert (first / "summary.csv").read_bytes() == (
        second / "summary.csv"
    ).read_bytes()
    assert (first / "aggregate.json").read_bytes() == (
        second / "aggregate.json"
    ).read_bytes()
    assert (first / "timings.csv").exists()
    with (first / "summary.csv").open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == [
            "rollout_id", "mean_risk", "pct_eu", "pct_hypo", "pct_hyper",
            "min_bg", "failure",
        ]
        assert [int(row["rollout_id"]) for row in reader] == [0, 1, 2]
    assert all(env.announced for env in SyntheticTerminalEnvironment.instances)
    assert json.loads((first / "run.json").read_text())["status"] == "complete"


def test_existing_evaluation_is_preserved(
    synthetic_env: None, tmp_path: Path,
) -> None:
    """Require a separate root for repeat checks instead of replacing results."""
    from src.evaluation import evaluate

    directory = evaluate("bb", "adult#001", rollouts=1, days=1, workers=1,
                         output_root=tmp_path)
    previous = (directory / "summary.csv").read_bytes()
    with pytest.raises(FileExistsError):
        evaluate("bb", "adult#001", rollouts=1, days=1, workers=1,
                 output_root=tmp_path)
    assert (directory / "summary.csv").read_bytes() == previous


def test_failed_rollouts_retain_partial_files(
    synthetic_env: None, tmp_path: Path,
) -> None:
    """Record failed rollouts rather than silently dropping them from a summary."""
    from src.evaluation import evaluate

    with pytest.raises(RuntimeError, match="failed"):
        evaluate("broken", "adult#001", rollouts=2, days=1, workers=1,
                 output_root=tmp_path, controller_factory=BrokenController)
    directory = tmp_path / "broken/adult#001/seed0"
    manifest = json.loads((directory / "run.json").read_text())
    assert manifest["status"] == "failed"
    assert len(manifest["errors"]) == 2
    assert not (directory / "summary.csv").exists()
    assert len(list((directory / "rollouts").glob("*.failure.json"))) == 2
    for path in (directory / "rollouts").glob("*.csv"):
        assert len(list(csv.DictReader(path.open()))) == 1


@pytest.mark.parametrize("argument,value", [
    ("seed", -1), ("seed", 3), ("seed", True),
    ("days", 0), ("days", True), ("days", 1.5),
    ("rollouts", 0), ("rollouts", 5556), ("workers", 0), ("workers", True),
])
def test_invalid_evaluations_fail_before_creating_output(
    tmp_path: Path, argument: str, value: object,
) -> None:
    """Reject invalid repeat indices, budgets and worker counts."""
    from src.evaluation import evaluate

    options = {"rollouts": 1, "days": 1, "workers": 1, argument: value}
    root = tmp_path / "results"
    with pytest.raises(ValueError):
        evaluate("bb", "adult#001", output_root=root, **options)
    assert not root.exists()
