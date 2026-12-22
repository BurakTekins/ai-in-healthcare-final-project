"""Check complete raw horizons and paired T09 comparisons."""

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.t09_report import check_pairs, read_trajectory, verify_manifest
from src.evaluation import evaluation_seeds


def test_full_finite_undershoot_requires_matching_error(tmp_path: Path) -> None:
    """Preserve negative readings only with the expected T06 failure."""
    path = tmp_path / "rollout_00000.csv"
    path.write_text("step,bg\n0,100\n1,-0.125\n2,180\n")
    with pytest.raises(ValueError):
        read_trajectory(path, 3, 0, 42)
    sidecar = path.with_suffix(".failure.json")
    error = dict(rollout_id=0, seed=42, sensor_seed=43,
                 error="ValueError: Glucose readings must be finite and nonnegative")
    sidecar.write_text(json.dumps(error))
    metrics = read_trajectory(path, 3, 0, 42)
    assert metrics["failure"] and metrics["negative_steps"] == 1
    assert metrics["min_bg"] == -0.125
    assert metrics["pct_hypo"] == pytest.approx(100 / 3)
    for change in (dict(seed=45), dict(error="ValueError: unrelated")):
        sidecar.write_text(json.dumps(dict(error, **change)))
        with pytest.raises(ValueError):
            read_trajectory(path, 3, 0, 42)


@pytest.mark.parametrize("steps", ["0,100", "1,100\n1,100", "0,100\n1,inf"])
def test_incomplete_or_invalid_trajectory(tmp_path: Path, steps: str) -> None:
    """Refuse partial, incorrectly indexed and nonfinite trajectories."""
    path = tmp_path / "raw.csv"
    path.write_text(f"step,bg\n{steps}\n")
    with pytest.raises(ValueError):
        read_trajectory(path, 2, 0, 42)


def test_matched_cases_require_both_seeds_and_unique_ids() -> None:
    """A duplicate, missing case or sensor substitution invalidates pairing."""
    cases = pd.DataFrame(dict(patient=["child#002"] * 2, repeat=[0, 0],
                              rollout_id=[0, 1], seed=[4, 6], sensor_seed=[5, 7]))
    check_pairs(cases, cases.iloc[::-1])
    for invalid in (cases.head(1), cases.assign(sensor_seed=[5, 8]),
                    pd.concat([cases, cases])):
        with pytest.raises(ValueError):
            check_pairs(cases, invalid)


def test_manifest_requires_real_controller_and_test_block() -> None:
    """Require full T06 settings and D009 even for future PID inputs."""
    patient = "adult#002"
    seeds = evaluation_seeds(patient, 0, 100)
    run = dict(patient=patient, repeat=0, method="pid", days=10, rollouts=100,
               status="complete", controller_factory=None, announce_meals=False,
               test_seeds=seeds, sensor_seeds=[s + 1 for s in seeds],
               gains_input={"sha256": "a" * 64}, pid_gains={"kp": -0.01})
    verify_manifest(run, patient, "pid")
    for change in (dict(test_seeds=seeds[::-1]), dict(status="running"),
                   dict(controller_factory="custom"), dict(gains_input=None)):
        with pytest.raises(ValueError):
            verify_manifest(dict(run, **change), patient, "pid")
