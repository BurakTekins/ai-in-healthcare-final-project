"""Retain enough context to diagnose a failed validation candidate."""

import json
from pathlib import Path
from typing import Any

import pytest


def test_failure_records_candidate_and_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Identify a failed simulation without dropping or replacing its run."""
    from src import pid_tuning

    def fail_rollout(
        method: str, patient: str, repeat: int,
        gains: tuple[float, float, float], seed: int, days: int,
    ) -> dict[str, Any]:
        raise RuntimeError("synthetic simulator error")

    monkeypatch.setattr(pid_tuning, "_validation_rollout", fail_rollout)
    directory = tmp_path / "run"
    settings = pid_tuning.load_search_settings()
    with pytest.raises(RuntimeError, match="synthetic simulator error"):
        pid_tuning.search_gains("pid_ma", "child#001", output_dir=directory)
    manifest = json.loads((directory / "run.json").read_text())
    candidate = manifest["active_candidate"]
    assert candidate["round"] == candidate["rollout_id"] == 0
    assert candidate["seed"] == pid_tuning.validation_seeds("child#001", 0, 3)[0]
    for axis in pid_tuning.AXES:
        assert candidate[axis] == settings["initial_grid"][axis][0]


@pytest.mark.parametrize("risk", [float("nan"), float("inf"), -1.0])
def test_invalid_candidate_risk_cannot_win(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, risk: float,
) -> None:
    """Fail visibly instead of selecting or silently excluding a broken run."""
    from src import pid_tuning

    def bad_risk(
        method: str, patient: str, repeat: int,
        gains: tuple[float, float, float], seed: int, days: int,
    ) -> dict[str, Any]:
        return {"mean_risk": risk, "sensor_seed": seed + 1}

    monkeypatch.setattr(pid_tuning, "_validation_rollout", bad_risk)
    directory = tmp_path / "run"
    with pytest.raises(ValueError, match="risk"):
        pid_tuning.search_gains("pid", "adult#001", output_dir=directory)
    assert json.loads((directory / "run.json").read_text())["status"] == "failed"


def test_existing_run_directory_is_never_overwritten(tmp_path: Path) -> None:
    """Preserve previous failed and successful run directories."""
    from src import pid_tuning

    directory = tmp_path / "run"
    directory.mkdir()
    marker = directory / "existing-result.txt"
    marker.write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError):
        pid_tuning.search_gains("pid", "adult#001", output_dir=directory)
    assert marker.read_text() == "preserve"
