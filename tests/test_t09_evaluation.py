"""Test validation-only checkpoint mapping and matched T09 comparisons."""

import json
from pathlib import Path

import pytest

from scripts.t09_evaluate import checkpoint_plan, successful_runs


def test_checkpoint_aliases_preserve_all_rules() -> None:
    """One evaluation per distinct model, including the final-epoch tie."""
    selection = dict(released=28, strict=28, minimum_risk=94, final=100)
    assert checkpoint_plan(selection, target=True) == {
        28: ["released", "strict"], 94: ["minimum_risk"], 100: ["final"],
    }
    assert checkpoint_plan(selection, target=False) == {28: ["released"]}
    selection.update(strict=None, released=100)
    assert checkpoint_plan(selection, target=True) == {
        100: ["released", "final"], 94: ["minimum_risk"],
    }
    with pytest.raises(ValueError):
        checkpoint_plan(dict(selection, minimum_risk=101), target=True)


def test_training_log_preserves_failed_attempt_without_counting_twice(
    tmp_path: Path,
) -> None:
    """Reject gaps or duplicate successes instead of choosing by test score."""
    log = tmp_path / "training_runs.csv"
    header = "utc,patient,repeat,epochs,run_id,status,exit_code\n"
    failed = "time,child#002,0,100,old,failed,1\n"
    success = "time,child#002,0,100,new,completed,0\n"
    log.write_text(header + failed + success)
    assert successful_runs(log, {"child#002"}, 0) == {"child#002": "new"}
    with pytest.raises(ValueError):
        successful_runs(log, {"child#002", "adult#002"}, 0)
    log.write_text(header + failed + success + success.replace("new", "extra"))
    with pytest.raises(ValueError):
        successful_runs(log, {"child#002"}, 0)
