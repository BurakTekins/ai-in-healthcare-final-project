"""Exercise the T06 interface on a tiny, real transfer rollout."""

from pathlib import Path

import pytest
import torch

from scripts import t11_evaluate
from src import training
from src.evaluation import evaluate


def test_transfer_t06_readback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Require the original policy and paired test seeds on readback."""
    agent = training.build_agent("child#002", 0, training.Schedule(epochs=1))
    model = tmp_path / "policy.pt"
    torch.save({"policy": agent.policy.state_dict()}, model)
    folder = evaluate("rl_trans", "child#002", 0, rollouts=1, days=1,
                      workers=1, checkpoint=model, output_root=tmp_path)
    monkeypatch.setattr(t11_evaluate, "COUNT", 1)
    monkeypatch.setattr(t11_evaluate, "DAYS", 1)
    monkeypatch.setattr(t11_evaluate, "STEPS", 288)
    data = t11_evaluate.scores(folder, model, "child#002", "rl_trans")
    assert len(data) == 1
    assert data.sensor_seed.iloc[0] == data.seed.iloc[0] + 1
    with pytest.raises(ValueError):
        t11_evaluate.scores(folder, model, "child#003", "rl_trans")
