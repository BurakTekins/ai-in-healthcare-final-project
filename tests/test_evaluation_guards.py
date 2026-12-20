"""Preserve prior failures and freeze model inputs during an evaluation."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from src.agents.sac_gru import build_networks
from test_evaluation import FixedController, SyntheticTerminalEnvironment


def test_failure_sidecar_prevents_retry_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A failed initialization is a retained run even if no CSV was opened."""
    from src import evaluation

    def fail_environment(*args: object, **kwargs: object) -> None:
        raise RuntimeError("synthetic initialization failure")

    monkeypatch.setattr(evaluation, "BGEnv", fail_environment)
    monkeypatch.setattr(evaluation, "meal_scenario", lambda *args: None)
    path = tmp_path / "rollout.csv"
    with pytest.raises(RuntimeError, match="initialization failure"):
        evaluation.run_rollout(FixedController(), "adult#001", 0, 0, 1, path)
    failure = path.with_suffix(".failure.json")
    previous = failure.read_bytes()
    with pytest.raises(FileExistsError):
        evaluation.run_rollout(FixedController(), "adult#001", 0, 0, 1, path)
    assert failure.read_bytes() == previous


def test_unexpected_effective_seed_stops_before_stepping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Reject silent seed changes even when the requested base was valid."""
    from src import evaluation

    class WrongSeedEnvironment(SyntheticTerminalEnvironment):
        """Return inconsistent setup metadata only for this unit test."""

        def reset(self) -> tuple:
            obs, info = super().reset()
            info["seeds"]["sensor"] += 1
            return obs, info

    monkeypatch.setattr(evaluation, "BGEnv", WrongSeedEnvironment)
    monkeypatch.setattr(evaluation, "meal_scenario", lambda *args: None)
    with pytest.raises(ValueError, match="seeds"):
        evaluation.run_rollout(
            FixedController(), "adult#001", 0, 0, 1, tmp_path / "rollout.csv",
        )
    assert WrongSeedEnvironment.instances[-1].steps == 0


def test_checkpoint_input_is_frozen_for_every_rollout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Changing the source file must not change policies midway through a run."""
    from src import evaluation

    policy, _, _ = build_networks((2, 48), 1)
    checkpoint = tmp_path / "policy.pt"
    torch.save({"policy": policy.state_dict()}, checkpoint)
    original = checkpoint.read_bytes()
    copies = []

    def fake_job(job: dict[str, Any]) -> dict[str, Any]:
        frozen = job["checkpoint"]
        assert frozen.resolve() != checkpoint.resolve()
        assert frozen.read_bytes() == original
        copies.append(frozen)
        checkpoint.write_bytes(b"source changed after the run started")
        return {
            "summary": {"rollout_id": job["rollout_id"], "mean_risk": 1.0,
                        "pct_eu": 100.0, "pct_hypo": 0.0, "pct_hyper": 0.0,
                        "min_bg": 100.0, "failure": False},
            "timing": {"rollout_id": job["rollout_id"], "seed": 2666660,
                       "sensor_seed": 2666661, "steps": 288, "seconds": 0.1},
        }

    monkeypatch.setattr(evaluation, "_run_job", fake_job)
    directory = evaluation.evaluate(
        "rl_scratch", "adult#001", checkpoint=checkpoint, rollouts=2,
        days=1, workers=1, output_root=tmp_path / "results",
    )
    assert len(copies) == 2 and copies[0] == copies[1]
    assert copies[0].is_relative_to(directory / "rollouts")
    assert json.loads((directory / "run.json").read_text())["status"] == "complete"
