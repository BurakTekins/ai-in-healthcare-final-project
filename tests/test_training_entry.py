"""Check the documented T08 file entry point and validation safeguards."""

from pathlib import Path
import subprocess
import sys

import pytest

from src import training
from src.seeds import seed_block


def test_direct_training_help() -> None:
    """Show usage from the project root without starting a run."""
    result = subprocess.run(
        [sys.executable, "scripts/train.py", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=True,
    )
    assert "--resume" in result.stdout
    assert "--epochs" in result.stdout


def test_validation_capacity_includes_sensor_increment() -> None:
    """Reject excessive validation requests before building the simulator."""
    block = seed_block("validation", "adult#001", 0)
    schedule = training.Schedule(epochs=block.end - block.start)
    with pytest.raises(ValueError, match="exhausted"):
        training.build_agent("adult#001", 0, schedule)


def test_selection_requires_every_checkpoint(tmp_path: Path) -> None:
    """Do not select from incomplete checkpoint archives."""
    rows = [dict(epoch=1, validation_steps=2880, mean_return=-5,
                 mean_risk=5, min_bg=70, max_bg=160)]
    with pytest.raises(FileNotFoundError):
        training.select_checkpoints(rows, tmp_path)
