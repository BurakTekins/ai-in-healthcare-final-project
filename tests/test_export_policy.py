"""Check the T08 policy export boundary used by T06."""

from pathlib import Path

import pytest
import torch

from scripts.export_policy import export_policy


def test_export_preserves_weights_and_source(tmp_path: Path) -> None:
    """Publish the chosen policy without replay or optimizer data."""
    source = tmp_path / "itr_2.pt"
    weights = {"weight": torch.tensor([0.25])}
    torch.save({
        "networks": {"policy": weights}, "row": {"epoch": 3},
        "metadata": {"patient": "adult#001", "repeat": 0, "revision": "abc"},
        "replay": {"values": torch.ones(2)},
    }, source)
    original = source.read_bytes()
    target = tmp_path / "policy.pt"
    export_policy(source, target)
    saved = torch.load(target, map_location="cpu", weights_only=True)
    assert "replay" not in saved
    assert saved["epoch"] == 3
    assert saved["metadata"]["patient"] == "adult#001"
    assert torch.equal(saved["policy"]["weight"], weights["weight"])
    with pytest.raises(FileExistsError):
        export_policy(source, target)
    assert source.read_bytes() == original


def test_export_rejects_invalid_weights(tmp_path: Path) -> None:
    """Fail before publishing nonfinite tensors."""
    source = tmp_path / "itr_0.pt"
    torch.save({
        "networks": {"policy": {"weight": torch.tensor([float("nan")])}},
        "row": {"epoch": 1}, "metadata": {},
    }, source)
    target = tmp_path / "policy.pt"
    with pytest.raises(ValueError):
        export_policy(source, target)
    assert not target.exists()
