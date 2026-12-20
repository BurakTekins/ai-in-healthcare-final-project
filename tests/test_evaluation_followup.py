"""Regression coverage for upstream eval artifacts and configured history."""

from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
import yaml

from bgp.rlkit.torch.sac.policies import MakeDeterministic
from src import evaluation
from src.agents.sac_gru import SACGRUController, build_networks


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("filename", ["eval_itr_1.pkl", "eval_params.pkl"])
def test_bare_upstream_eval_policy(
    tmp_path: Path, wrapped: bool, filename: str,
) -> None:
    """Load the exact bare-object format used by save_itr_params."""
    policy, _, _ = build_networks((2, 48), 1)
    path = tmp_path / filename
    joblib.dump(MakeDeterministic(policy) if wrapped else policy, path)
    loaded = evaluation.load_checkpoint(path)
    reference = SACGRUController(policy)
    for controller in (loaded, reference):
        controller.reset({"basal": 0.02})
    obs = np.zeros((48, 2))
    info = {"raw_obs": np.linspace(0, 150, 96)}
    assert loaded.act(obs, info) == pytest.approx(reference.act(obs, info))
    assert all(p.device.type == "cpu" for p in loaded.policy.parameters())


@pytest.mark.parametrize("hours,minutes", [(2, 5), (4, 10)])
def test_state_checkpoint_uses_configured_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    hours: int, minutes: int,
) -> None:
    """Reconstruct policy history from both environment configuration fields."""
    config = tmp_path / "env.yaml"
    config.write_text(yaml.safe_dump({
        "history_hours": hours, "sample_minutes": minutes,
    }), encoding="utf-8")
    monkeypatch.setattr(evaluation, "ENV_CONFIG_PATH", config)
    length = hours * 60 // minutes
    policy, _, _ = build_networks((2, length), 1)
    path = tmp_path / "policy.pth"
    torch.save(policy.state_dict(), path)
    loaded = evaluation.load_checkpoint(path)
    assert loaded.policy.signal_length == length
    for name, weight in policy.state_dict().items():
        assert torch.equal(loaded.policy.state_dict()[name], weight)


@pytest.mark.parametrize("payload", [None, 123, [1, 2], {"policy": 123}])
def test_unsupported_bare_checkpoint_is_rejected(
    tmp_path: Path, payload: object,
) -> None:
    """Keep unsupported objects from becoming fallback policies."""
    path = tmp_path / "invalid.pkl"
    joblib.dump(payload, path)
    with pytest.raises(ValueError, match="policy"):
        evaluation.load_checkpoint(path)
