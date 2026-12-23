"""Exercise the watcher on an isolated short SAC run and a real guard error."""

from pathlib import Path
from typing import Any

import pytest
import torch

from scripts import t10_recovery as recovery
from src import t10, training
from src.seeds import seed_block


def test_watcher_restores_then_runs_next_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the original queue handoff without touching a project run."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    schedule = training.Schedule(epochs=2, training_steps=3, validation_steps=4)
    paths = t10._paths
    build = training.build_agent
    metadata = training._metadata
    train_epoch = training.train_epoch
    log = tmp_path / "training_runs.csv"
    log.write_text("utc,patient,repeat,epochs,run_id,status\n")
    marker = tmp_path / "exit"
    marker.write_text("1\n")
    monkeypatch.setattr(recovery, "SCHEDULE", schedule)
    monkeypatch.setattr(recovery, "LOG", log)
    monkeypatch.setattr(recovery, "EXIT", marker)
    monkeypatch.setattr(t10, "_paths", lambda root, run_id: paths(tmp_path, run_id))
    monkeypatch.setattr(training, "_metadata",
                        lambda p, r, s, d: metadata(p, r, s, device))
    monkeypatch.setattr(training, "build_agent",
                        lambda p, r, s, d: build(p, r, s, device))
    for index, earlier in enumerate(recovery.ORDER[:-2]):
        for status in ("started", "completed"):
            recovery._record(earlier, f"previous{index}", status)
    patient, final = recovery.ORDER[-2:]
    parent = "ma_partial"
    recovery._record(patient, parent, "started")

    def force_boundary(agent: Any) -> dict:
        if agent._n_env_steps_total:
            env = agent.training_env.base
            env.seeds = dict.fromkeys(env.seeds, env.block.end - 1)
        return train_epoch(agent)

    with monkeypatch.context() as patch:
        patch.setattr(training, "train_epoch", force_boundary)
        with pytest.raises(ValueError, match="Seed block exhausted"):
            t10.train(patient, 0, schedule, parent, device=device)
    recovery._record(patient, parent, "failed")
    recovery.watch()
    records = recovery._history()
    assert recovery.pending(records) == (6, None)
    assert records[-4]["run_id"] == parent + "_continued"
    assert records[-1]["patient"] == final
    assert records[-1]["status"] == "completed"
    for item in (records[-3], records[-1]):
        output, models = paths(tmp_path, item["run_id"])
        assert (models / "selected.pt").is_file()
        assert (output / "selection.json").is_file()
        state = torch.load(models / "itr_1.pt", weights_only=True, map_location="cpu")
        assert state["row"]["epoch"] == 2
        assert state["row"]["validation_seed"] == (
            seed_block("validation", item["patient"], 0).start + 3
        )
        if item["patient"] == patient:
            assert state["row"]["training_first_seed"] == (
                recovery.extension(patient, 0, schedule).start + 1
            )
        else:
            assert state["row"]["training_seed"] < 1_000_000
