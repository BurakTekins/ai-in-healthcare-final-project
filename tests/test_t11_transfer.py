"""Check the D010 transfer, D012 reward, exports and Drive restart."""

from pathlib import Path
import json

import pytest
import torch

from src import training
from src.t11 import (
    EPOCHS, POINTS, TARGETS, build_transfer, source_for, train_target,
)


def test_t11_protocol() -> None:
    """Only the six targets can receive same-group weights."""
    assert len(TARGETS) == 6
    assert EPOCHS == 50 and list(POINTS) == [0, 5, 10, 25, 50]
    for group in ("adult", "adolescent", "child"):
        for number in (2, 3):
            assert source_for(f"{group}#{number:03d}") == f"{group}#001"
        with pytest.raises(ValueError):
            source_for(f"{group}#001")
    with pytest.raises(ValueError):
        source_for("child#004")


def source_file(path: Path) -> Path:
    """Construct a small unit-test archive using the actual network shapes."""
    agent = training.build_agent("child#001", 0, training.Schedule(epochs=1))
    networks = {k: getattr(agent, k).state_dict()
                for k in ("policy", "qf", "vf", "target_vf")}
    with torch.no_grad():
        next(agent.vf.parameters()).fill_(0.25)
        next(agent.target_vf.parameters()).fill_(-0.25)
    torch.save(dict(epoch=1, networks=networks, metadata=dict(
        method="rl_scratch", patient="child#001", repeat=0)), path)
    return path


def test_fresh_agent_copies_source_and_resets_target(tmp_path: Path) -> None:
    """Copy the three warm-start networks and initialize the target from VF."""
    path = source_file(tmp_path / "source.pt")
    original = torch.load(path, weights_only=True)["networks"]
    schedule = training.Schedule(epochs=2, training_steps=2, validation_steps=2)
    agent = build_transfer("child#002", path, schedule, "cpu")
    for name in ("policy", "qf", "vf"):
        torch.testing.assert_close(getattr(agent, name).state_dict(), original[name])
    torch.testing.assert_close(agent.target_vf.state_dict(), original["vf"])
    assert agent.training_env.termination_penalty is None
    assert agent.training_env.reward_bias == 100
    assert agent.replay_buffer._size == 0
    assert not agent.policy_optimizer.state
    assert agent.training_env.patient_name == "child#002"
    with pytest.raises(ValueError):
        build_transfer("adult#002", path, schedule, "cpu")


def test_drive_resume_and_export(tmp_path: Path) -> None:
    """Use a new local cache after interruption without repeating epoch one."""
    source = source_file(tmp_path / "source.pt")
    schedule = training.Schedule(epochs=2, training_steps=3, validation_steps=4)
    store = tmp_path / "store"
    args = ("child#003", source, schedule, "cpu", store)
    train_target(*args, cache=tmp_path / "cache1", stop_after=1)
    models = store / "checkpoints/t11/child#003"
    first = (models / "itr_0.pt").read_bytes()
    assert not (models / "itr_1.pt").exists()
    train_target(*args, cache=tmp_path / "cache2")
    assert (models / "itr_0.pt").read_bytes() == first
    state = torch.load(models / "itr_1.pt", weights_only=True)
    assert state["counters"]["_n_env_steps_total"] == 6
    assert state["row"]["validation_seed"] == (
        torch.load(models / "itr_0.pt", weights_only=True)["row"]["validation_seed"] + 2
    )
    results = store / "results/t11/child#003"
    choice = json.loads((results / "selection.json").read_text())
    assert choice["released"] in (1, 2)
    assert torch.load(models / "epoch_0.pt", weights_only=True)["epoch"] == 0
    policy = torch.load(models / "selected.pt", weights_only=True)
    assert policy["epoch"] == choice["released"]
    assert policy["metadata"]["method"] == "rl_trans"
    with pytest.raises(ValueError):
        train_target("child#003", source, training.Schedule(epochs=3),
                     "cpu", store, cache=tmp_path / "cache3")
