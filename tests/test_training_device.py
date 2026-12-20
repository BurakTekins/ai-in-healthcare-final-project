"""Check explicit CPU and CUDA training, including RNG recovery."""

from pathlib import Path

import pytest
import torch

from scripts.train import parse_args
from src.checkpoints import restore_epochs, save_epoch
from src.training import Schedule, build_agent, train_epoch, validate


def test_cpu_default_and_explicit_cuda() -> None:
    """Leave the locked CPU workflow unchanged and accept CUDA on request."""
    args = ["--method", "rl_scratch", "--patient", "adult#001", "--seed", "0"]
    assert parse_args(args).device == "cpu"
    assert parse_args([*args, "--device", "cuda"]).device == "cuda"


def test_missing_cuda_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never mislabel CPU measurements as GPU timings."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        build_agent("adult#001", 0, Schedule(), device="cuda")


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_device_updates_and_restores(
    tmp_path: Path, device: str
) -> None:
    """Compare live and restored training on every available backend."""
    schedule = Schedule(epochs=2, training_steps=2, validation_steps=2)
    agent = build_agent("adult#001", 0, schedule, device=device)
    assert agent.log_alpha.device.type == device
    for network in agent.networks:
        assert all(p.device.type == device for p in network.parameters())
    initial = [p.detach().clone() for p in agent.policy.parameters()]
    row = dict(epoch=1, **train_epoch(agent), **validate(agent, 1))
    assert any(
        not torch.equal(old, current)
        for old, current in zip(initial, agent.policy.parameters(), strict=True)
    )
    save_epoch(agent, tmp_path, row, {"device": device})
    expected = train_epoch(agent)
    restored = build_agent("adult#001", 0, schedule, device=device)
    restore_epochs(restored, tmp_path, {"device": device})
    assert train_epoch(restored) == expected
    for left, right in zip(agent.networks, restored.networks, strict=True):
        torch.testing.assert_close(
            left.state_dict(), right.state_dict(), atol=0, rtol=0
        )
