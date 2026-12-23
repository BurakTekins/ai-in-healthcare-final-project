"""Verify PID matching when T06 rejects every trace in a group."""

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import t11_evaluate as report


def test_only_undershoots_match_pid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain every failure even when the partial summary is header-only."""
    monkeypatch.setattr(report, "COUNT", 1)
    monkeypatch.setattr(report, "STEPS", 2)
    patient = "child#002"
    seed, = report.evaluation_seeds(patient, 0, 1)
    model = tmp_path / "policy.pt"
    model.write_bytes(b"test policy")
    error = dict(rollout_id=0, error=report.BG_ERROR)
    record = dict(
        patient=patient, method="rl_trans", repeat=0, days=report.DAYS,
        rollouts=1, test_seeds=[seed], sensor_seeds=[seed + 1],
        controller_factory=None, announce_meals=False, status="failed",
        errors=[error], checkpoint_input={"sha256": report.digest(model)},
        frozen_checkpoint=model.name,
    )
    (tmp_path / "run.json").write_text(json.dumps(record))
    (tmp_path / "partial_summary.csv").write_text(
        "rollout_id,mean_risk,pct_eu,pct_hypo,pct_hyper,min_bg,failure\n"
    )
    raw = tmp_path / "rollouts/rollout_00000.csv"
    raw.parent.mkdir()
    raw.write_text("step,bg\n0,90\n1,-0.0001\n")
    raw.with_suffix(".failure.json").write_text(json.dumps(
        dict(error, seed=seed, sensor_seed=seed + 1)
    ))
    data = report.scores(tmp_path, model, patient, "rl_trans")
    pid = pd.DataFrame([dict(patient=patient, repeat=0, rollout_id=0,
                             seed=seed, sensor_seed=seed + 1, mean_risk=5.0)])
    assert report.compare(data, pid)["failure_rate"] == 100
    with pytest.raises(ValueError, match="Unmatched PID scenarios"):
        report.compare(data, pid.assign(seed=seed + 2))
