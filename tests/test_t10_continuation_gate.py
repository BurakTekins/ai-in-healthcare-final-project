"""Ensure the T09 continuation resolves only its own recorded failure."""

from pathlib import Path

import pytest

from scripts.t10_queue import ready_targets


def test_matching_recovery_required(tmp_path: Path) -> None:
    """Require a successful, matching continuation and preserve the audit log."""
    log = tmp_path / "training_runs.csv"
    original = "utc,patient,repeat,epochs,run_id,status,exit_code\n"
    for group in ("child", "adolescent", "adult"):
        for number in (1, 2, 3):
            patient = f"{group}#{number:03d}"
            row = f"time,{patient},0,100,{group}{number}"
            original += f"{row},started,\n"
            result = "failed,1" if patient == "adolescent#002" else "completed,0"
            original += f"{row},{result}\n"
    prefix = "time,adolescent#002,0,100,adolescent2_continued"
    for wrong in ("", f"{prefix},completed,0\n",
                  f"{prefix},started,\n{prefix},failed,1\n",
                  "time,adolescent#002,0,100,other_continued,started,\n"
                  "time,adolescent#002,0,100,other_continued,completed,0\n"):
        log.write_text(original + wrong)
        with pytest.raises(RuntimeError, match="adolescent#002"):
            ready_targets(log)
    recovered = original + f"{prefix},started,\n{prefix},completed,0\n"
    log.write_text(recovered)
    assert len(ready_targets(log)) == 6
    assert log.read_text() == recovered
