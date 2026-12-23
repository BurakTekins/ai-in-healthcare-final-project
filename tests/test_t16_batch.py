"""Check complete-cohort execution and failure retention with synthetic input."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from test_t16_execution import pair_job


@pytest.fixture
def synthetic_plan(pair_job: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
                   tmp_path: Path) -> Path:
    """Supply six artificial model inputs, never trained-policy results."""
    from src import t16

    store = tmp_path / "store"
    rows = []
    for group in ("child", "adolescent", "adult"):
        for number in (2, 3):
            patient = f"{group}#{number:03d}"
            checkpoint = store / "checkpoints" / f"{group}_{number}.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(pair_job["checkpoint"].read_bytes())
            rows.append(dict(patient=patient, repeat=0, checkpoint=checkpoint,
                             sha256=pair_job["sha256"], epoch=2))
    monkeypatch.setattr(t16, "load_plan", lambda store: rows)
    return store


def test_batch_writes_all_six_patients_and_refuses_overwrite(
    synthetic_plan: Path, tmp_path: Path,
) -> None:
    """Publish only after all scheduled pairs complete."""
    from src.t16 import run_experiment

    output = tmp_path / "completed"
    run_experiment(synthetic_plan, output, workers=1, rollouts=1, days=1)
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["errors"] == []
    pairs = pd.read_csv(output / "paired_rollouts.csv")
    assert len(pairs) == 6
    assert pairs.patient.nunique() == 6
    assert (pairs.mean_bg_difference == 20.0).all()
    assert len(pd.read_csv(output / "comparison.csv")) == 24
    with pytest.raises(FileExistsError):
        run_experiment(synthetic_plan, output, workers=1, rollouts=1, days=1)


def test_batch_keeps_successful_pairs_but_does_not_publish_incomplete_cohort(
    synthetic_plan: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One failed pair must remain visible and block the completed table."""
    from src import t16

    original = t16.run_pair

    def fail_last(job: dict[str, Any]) -> dict[str, Any]:
        if job["patient"] == "adult#003":
            raise RuntimeError("synthetic batch failure")
        return original(job)

    monkeypatch.setattr(t16, "run_pair", fail_last)
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="failed"):
        t16.run_experiment(synthetic_plan, output, workers=1, rollouts=1, days=1)
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["errors"][0]["patient"] == "adult#003"
    assert len(pd.read_csv(output / "partial_pairs.csv")) == 5
    assert not (output / "paired_rollouts.csv").exists()
    assert not (output / "comparison.csv").exists()
