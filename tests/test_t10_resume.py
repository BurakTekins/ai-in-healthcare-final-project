"""Ensure T10 recovery preserves the complete online learning state."""

from pathlib import Path

import pytest
import torch

from src import t10
from src.agents.sac_gru import SACGRU
from src.training import Schedule


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_interrupted_run_matches_continuous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """Interrupt the second validation, resume, and compare the new checkpoint."""
    options = dict(patient="child#002", repeat=0, root=tmp_path, device=device,
                   schedule=Schedule(epochs=2, training_steps=3, validation_steps=4))
    t10.train(run_id="full", **options)
    original = t10.validate

    def interrupt(agent: SACGRU, epoch: int) -> dict:
        if epoch == 2:
            raise RuntimeError("validation interrupted")
        return original(agent, epoch)

    with monkeypatch.context() as patch:
        patch.setattr(t10, "validate", interrupt)
        with pytest.raises(RuntimeError, match="validation interrupted"):
            t10.train(run_id="restart", **options)
    t10.train(run_id="restart", resume=True, **options)
    models = tmp_path / "checkpoints/t10"
    first, second = [
        torch.load(models / run / "itr_1.pt", weights_only=True, map_location="cpu")
        for run in ("full", "restart")
    ]
    for key in ("networks", "optimizers", "replay", "log_alpha", "torch_rng"):
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    if device == "cuda":
        assert torch.equal(first["cuda_rng"], second["cuda_rng"])
    for key, value in first["row"].items():
        if key != "epoch_seconds":
            assert second["row"][key] == value
