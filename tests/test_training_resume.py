"""Exercise interruption and restart using real simulator and SAC steps."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from src import training
from src.seeds import seed_block


def test_resume_matches_uninterrupted_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay a failed epoch without overwriting the last complete one."""
    schedule = training.Schedule(epochs=2, training_steps=2, validation_steps=3)
    options = dict(patient="adult#001", repeat=0, schedule=schedule, root=tmp_path)
    training.run_training(run_id="whole", **options)
    original = training.validate

    def interrupt(*args: Any, **kwargs: Any) -> dict:
        if (tmp_path / "checkpoints/t08/restart/itr_0.pt").exists():
            raise RuntimeError("simulated interruption")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(training, "validate", interrupt)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            training.run_training(run_id="restart", **options)

    models = tmp_path / "checkpoints/t08"
    saved = (models / "restart/itr_0.pt").read_bytes()
    with pytest.raises(FileExistsError):
        training.run_training(run_id="restart", **options)
    with pytest.raises(ValueError):
        training.run_training(
            run_id="restart", resume=True, **{**options, "repeat": 1}
        )
    training.run_training(run_id="restart", resume=True, **options)
    assert (models / "restart/itr_0.pt").read_bytes() == saved
    expected, actual = [
        torch.load(models / run / "itr_1.pt", weights_only=True)
        for run in ("whole", "restart")
    ]
    for key in ("networks", "optimizers", "log_alpha", "replay", "torch_rng"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    output = tmp_path / "results/t08/restart"
    rows = list(csv.DictReader((output / "metrics.csv").read_text().splitlines()))
    assert len(rows) == 2
    assert [int(row["updates"]) for row in rows] == [1, 3]
    assert [int(row["validation_steps"]) for row in rows] == [3, 3]
    valid = seed_block("validation", "adult#001", 0)
    train = seed_block("training", "adult#001", 0)
    for epoch, row in enumerate(rows, 1):
        assert int(row["validation_seed"]) == valid.seed_at(epoch)
        assert int(row["validation_sensor"]) == valid.seed_at(epoch + 1)
        assert train.start < int(row["training_seed"]) < train.end
        assert float(row["min_bg"]) <= float(row["max_bg"])
        assert float(row["mean_risk"]) >= 0
    assert int(rows[1]["training_seed"]) > int(rows[0]["training_seed"])
    assert json.loads((output / "selection.json").read_text())["final"] == 2
    assert (output / "figure5a.png").stat().st_size > 0
    assert "simulated interruption" in (output / "attempts.jsonl").read_text()


def test_guard_reserves_sensor_before_training_reset() -> None:
    """Stop without advancing a seed when the sensor would cross a block."""
    block = seed_block("training", "child#001", 0)
    agent = training.build_agent("child#001", 0, training.Schedule())
    env = agent.training_env
    env.seeds = dict.fromkeys(env.seeds, block.end - 1)
    with pytest.raises(ValueError, match="exhausted"):
        env.reset()
    assert env.seeds["scenario"] == block.end - 1
