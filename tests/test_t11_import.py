"""Check the explicit Colab transfer boundary."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from scripts.t11_import import check_runtime, copy_state


def test_only_hardware_and_patch_runtime_can_change() -> None:
    """Keep the model, software stack and all experiment inputs fixed."""
    original = dict(hardware=dict(device="cuda", gpu="Tesla T4", driver="580",
                                  cuda="12.4", cudnn=90100, workspace=":4096:8"),
                    python="3.12.3", platform="colab", torch="2.5.1+cu124",
                    patient="child#003", source_sha256="source", repeat=0,
                    config={"epochs": 50}, sha256={"src/t11.py": "old"})
    new = deepcopy(original)
    new.update(platform="local", python="3.12.16")
    new["hardware"].update(gpu="NVIDIA GeForce RTX 4070 Laptop GPU", driver="620")
    check_runtime(original, new)
    for change in (dict(python="3.13.0"), dict(torch="2.6.0"), dict(repeat=1),
                   dict(source_sha256="other"), dict(config={"epochs": 51}),
                   dict(sha256={}), dict(patient="child#002"),
                   dict(hardware=dict(new["hardware"], cuda="13.0"))):
        with pytest.raises(ValueError):
            check_runtime(original, dict(new, **change))


def test_local_resume_copy_preserves_original_and_all_state(tmp_path: Path) -> None:
    """Preserve nested tensors and reject a conflicting input or overwrite."""
    src = tmp_path / "original.pt"
    dest = tmp_path / "resume.pt"
    state = dict(metadata={"old": 1}, row={"epoch": 21}, cuda_rng=torch.arange(5),
                 replay={"x": torch.tensor([1.0])}, optimizers=[{"step": 10}])
    torch.save(state, src)
    before = src.read_bytes()
    with pytest.raises(ValueError):
        copy_state(src, dest, {"old": 0}, {"new": 2})
    copy_state(src, dest, state["metadata"], {"new": 2})
    assert src.read_bytes() == before
    saved = torch.load(dest, weights_only=True)
    assert saved.pop("metadata") == {"new": 2}
    state.pop("metadata")
    torch.testing.assert_close(saved, state, atol=0, rtol=0)
    with pytest.raises(FileExistsError):
        copy_state(src, dest, {"old": 1}, {"new": 2})
