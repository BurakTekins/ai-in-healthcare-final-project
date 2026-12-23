"""T10 simulation, checkpoint and evaluation integration."""

import csv
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bgp.simglucose.simulation.scenario import CustomScenario
from src.training import Schedule, build_agent
from src.t10 import MealTrainingEnv, evaluate_selected, train


PATIENT = "adult#002"


@pytest.mark.parametrize("action", [-0.5, 0.25])
def test_training_uses_current_announced_grams(action: float) -> None:
    """Preserve the raw action and scale only the policy dose."""
    agent = build_agent(PATIENT, 0, Schedule())
    base = agent.training_env
    env = MealTrainingEnv(base)
    env.reset()
    simulator = base.env
    now = simulator.time
    simulator.scenario = CustomScenario(now, [
        (now, 4.0), (now + timedelta(minutes=4), 6.0),
        (now + timedelta(minutes=5), 15.0),
    ])
    simulator.CGM_hist[-1] = 140.0
    raw = np.array([action])
    env.step(raw)
    rate = max(0.0, action) * base.ideal_basal * 43.2 + 10 / base.CR / 5
    assert simulator.insulin_hist[-1] == pytest.approx(simulator.pump.bolus(rate))
    assert simulator.CHO_hist[-1] * 5 == pytest.approx(10)
    assert raw.item() == action
    assert base.residual_bolus is False


def test_t10_training_resume_and_selected_policy(tmp_path: Path) -> None:
    """Use independent validation pairs and the frozen T06 evaluation path."""
    schedule = Schedule(epochs=2, training_steps=3, validation_steps=4)
    options = dict(patient=PATIENT, repeat=0, schedule=schedule, root=tmp_path)
    run = train(run_id="short", **options)
    metadata = json.loads((run / "metadata.json").read_text())
    assert metadata["method"] == "rl_ma"
    assert metadata["schedule"]["epochs"] == 2
    rows = list(csv.DictReader((run / "metrics.csv").read_text().splitlines()))
    assert len(rows) == 2
    assert int(rows[1]["validation_seed"]) == int(rows[0]["validation_seed"]) + 2
    assert int(rows[1]["updates"]) > int(rows[0]["updates"])
    models = tmp_path / "checkpoints/t10/short"
    saved = (models / "itr_0.pt").read_bytes()
    train(run_id="short", resume=True, **options)
    assert (models / "itr_0.pt").read_bytes() == saved
    with pytest.raises(ValueError):
        train(run_id="short", resume=True, **dict(options, repeat=1))
    selected = json.loads((run / "selection.json").read_text())["released"]
    payload = torch.load(models / "selected.pt", weights_only=True)
    assert payload["epoch"] == selected
    assert payload["metadata"] == metadata
    directory = evaluate_selected(
        run_id="short", root=tmp_path, rollouts=1, days=1, workers=1,
    )
    assert directory == tmp_path / "results/rl_ma" / PATIENT / "seed0"
    manifest = json.loads((directory / "run.json").read_text())
    assert manifest["announce_meals"] is True
    assert manifest["status"] == "complete"
    assert manifest["method"] == "rl_ma"
    assert (directory / "summary.csv").is_file()
