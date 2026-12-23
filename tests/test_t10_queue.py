"""Check the T09 completion gate before launching T10."""

import csv
from pathlib import Path

import pytest

from scripts.t10_queue import ready_targets


PATIENTS = [f"{group}#{number:03d}" for group in ("child", "adolescent", "adult")
            for number in (1, 2, 3)]


def test_only_launch_after_all_nine_successes(tmp_path: Path) -> None:
    """Count distinct completed patients, then exclude the transfer sources."""
    log = tmp_path / "training_runs.csv"
    with log.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["utc", "patient", "repeat", "epochs", "run_id",
                         "status", "exit_code"])
        for i, patient in enumerate(PATIENTS):
            row = ["time", patient, 0, 100, f"run_{i}"]
            writer.writerow([*row, "started", ""])
            stream.flush()
            assert ready_targets(log) == []
            writer.writerow([*row, "completed", 0])
    assert ready_targets(log) == [p for p in PATIENTS if not p.endswith("001")]


def test_failed_training_blocks_queue(tmp_path: Path) -> None:
    """Keep failures explicit instead of treating a stopped batch as ready."""
    log = tmp_path / "training_runs.csv"
    log.write_text("utc,patient,repeat,epochs,run_id,status,exit_code\n"
                   "time,child#002,0,100,one,started,\n"
                   "time,child#002,0,100,one,failed,1\n")
    with pytest.raises(RuntimeError, match="child#002"):
        ready_targets(log)
