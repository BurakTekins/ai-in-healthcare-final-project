"""Verify extension execution without producing physiological claims."""

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest


class TerminalEnvironment:
    """Synthetic simulator with an immediate terminal flag and scheduled meals."""

    instances: list[Any] = []

    def __init__(self, patient_name: str, seed: int, meal_generator: Any,
                 announce_meals: bool = False) -> None:
        self.seed = seed
        self.factor = getattr(meal_generator, "multiplier", 1.0)
        self.steps = 0
        self.mode = None
        self.instances.append(self)

    def set_reward_mode(self, mode: str) -> None:
        self.mode = mode

    def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
        return np.zeros((48, 2)), {
            "bg": 100.0, "cgm": 100.0,
            "time": datetime(2018, 1, 2),
            "raw_obs": np.zeros(96),
            "patient_params": {"basal": 0.02},
            "seeds": {"numpy": self.seed, "scenario": self.seed,
                      "sensor": self.seed + 1},
        }

    def step(self, insulin_units: float) -> tuple:
        self.steps += 1
        return np.zeros((48, 2)), -1.0, True, False, {
            "bg": 100.0 * self.factor, "cgm": 999.0,
            "time": datetime(2018, 1, 2) + timedelta(minutes=5 * self.steps),
            "carbs": 50.0 * self.factor if self.steps == 5 else 0.0,
            "insulin": 0.1,
        }


class FixedPolicy:
    """Exercise controller reset and inference without a trained model."""

    def reset(self, patient_params: dict[str, Any]) -> None:
        self.calls = 0

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> float:
        self.calls += 1
        return 0.1


@pytest.fixture
def pair_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace inference and simulator only within execution tests."""
    from src import t16

    TerminalEnvironment.instances = []
    monkeypatch.setattr(t16, "BGEnv", TerminalEnvironment)
    monkeypatch.setattr(t16, "load_checkpoint", lambda path: FixedPolicy())
    checkpoint = tmp_path / "frozen.pt"
    checkpoint.write_bytes(b"synthetic fixture")
    return dict(patient="child#002", repeat=0, rollout_id=0, days=1,
                directory=tmp_path / "experiment", checkpoint=checkpoint,
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                baseline_root=None, torch_threads=1)


def test_pair_runs_full_horizon_and_preserves_existing_outputs(
    pair_job: dict[str, Any],
) -> None:
    """Both conditions use the T06 horizon despite terminal flags."""
    from src.t16 import run_pair

    result = run_pair(pair_job)
    assert result["mean_bg_baseline"] == 100.0
    assert result["mean_bg_increased"] == 120.0
    assert result["seed"] == 2033333
    assert result["sensor_seed"] == 2033334
    assert len(TerminalEnvironment.instances) == 2
    assert all(env.steps == 288 and env.mode == "evaluation"
               for env in TerminalEnvironment.instances)
    path = pair_job["directory"] / "rollouts/child#002/seed0/rollout_00000"
    baseline = path / "baseline.csv"
    assert len(pd.read_csv(baseline)) == 288
    saved = baseline.read_bytes()
    with pytest.raises(FileExistsError):
        run_pair(pair_job)
    assert baseline.read_bytes() == saved


def test_failure_keeps_partial_trace_and_error_sidecar(
    pair_job: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Incomplete trajectories must never become successful pairs."""
    from src.t16 import run_pair

    original = TerminalEnvironment.step

    def fail_after_one(self: TerminalEnvironment, dose: float) -> tuple:
        if self.steps == 1:
            raise RuntimeError("synthetic failure")
        return original(self, dose)

    monkeypatch.setattr(TerminalEnvironment, "step", fail_after_one)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        run_pair(pair_job)
    path = pair_job["directory"] / "rollouts/child#002/seed0/rollout_00000"
    assert len(pd.read_csv(path / "baseline.csv")) == 1
    error = json.loads((path / "failure.json").read_text())
    assert "synthetic failure" in error["error"]
    assert error["seed"] == 2033333


def test_changed_checkpoint_is_rejected_before_simulation(
    pair_job: dict[str, Any],
) -> None:
    """A frozen input cannot change between planning and execution."""
    from src.t16 import run_pair

    pair_job["checkpoint"].write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="checksum"):
        run_pair(pair_job)
    assert not TerminalEnvironment.instances
