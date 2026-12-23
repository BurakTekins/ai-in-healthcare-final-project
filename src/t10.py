"""RL-MA training and deterministic evaluation on the T08 and T06 adapters."""

from copy import deepcopy
from datetime import timedelta
from functools import partial, update_wrapper
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from scripts.export_policy import export_policy
from src import training
from src.agents.sac_gru import SACGRU, SACGRUController
from src.checkpoints import restore_epochs, save_epoch, validation_pair
from src.controllers.basal_bolus import BasalBolusController
from src.controllers.rl_ma import RLMAController
from src.env import BGEnv, _EpisodeScenario
from src.evaluation import evaluate, load_checkpoint


class MealTrainingEnv:
    """Intercept only simulator actions, leaving SAC replay actions intact."""

    def __init__(self, base: training._TrainingEnv) -> None:
        if base.residual_bolus or base.residual_basal or base.residual_PID:
            raise ValueError("RL-MA requires an unmodified SAC dose")
        self.base = base
        self.meals = BasalBolusController()
        self.native = base.env.scenario

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def reset(self) -> np.ndarray:
        """Run the D009 guarded reset and restart the T04 cooldown."""
        self.base.env.scenario = self.native
        obs = self.base.reset()
        self.native = self.base.env.scenario
        self.plan = self.native
        self.episode_start = self.base.env.time
        self.meals.reset(dict(basal=self.base.ideal_basal,
                              CR=self.base.CR, CF=self.base.CF))
        return obs

    def step(self, action: np.ndarray) -> tuple:
        """Preview exactly one sample without advancing the live meal plan."""
        raw = float(np.asarray(action).item())
        if not np.isfinite(raw):
            raise ValueError("Nonfinite training action")
        sim = self.base.env
        # As in T01, an externally supplied plan starts after history
        # initialization. Native scenarios already use the simulator clock.
        if sim.scenario is not self.plan:
            self.plan = _EpisodeScenario(
                deepcopy(sim.scenario), self.native.start_time,
                self.episode_start,
            )
            sim.scenario = self.plan
        minutes = self.meals.sample_minutes
        scenario = deepcopy(sim.scenario)
        carbs = sum(scenario.get_action(sim.time + timedelta(minutes=i)).meal
                    for i in range(minutes))
        bolus = self.meals.meal_bolus(carbs, float(sim.CGM_hist[-1]))
        # T08 scales its input once. Express the signed T04 dose in that
        # action space without clipping a meal to the policy maximum.
        units = self.base.ideal_basal * self.base.basal_scaling * minutes
        return self.base.step(max(0.0, max(0.0, raw) + bolus / units))


@torch.inference_mode()
def validate(agent: SACGRU, epoch: int) -> dict:
    """Use the D008 horizon with current meal announcements and no penalty."""
    base, sensor = validation_pair(agent.env.block, epoch)
    patient = agent.training_env.patient_name
    env = BGEnv(patient, base, None, announce_meals=True)
    env.set_reward_mode("evaluation")
    obs, info = env.reset()
    if info["seeds"] != dict(numpy=base, scenario=base, sensor=sensor):
        raise RuntimeError("Unexpected validation seeds")
    training.cache_simulator_parameters(env.upstream)
    controller = RLMAController(SACGRUController(agent.exploration_policy))
    controller.reset(info["patient_params"])
    readings = []
    total = 0.0
    for _ in range(agent.num_steps_per_eval):
        obs, reward, _, _, info = env.step(controller.act(obs, info))
        readings.append(info["bg"])
        total += reward
    return dict(validation_seed=base, validation_sensor=sensor,
                validation_steps=len(readings),
                mean_return=total / len(readings),
                max_bg=max(readings), **training.trajectory_metrics(readings))


def _paths(root: Path, run_id: str) -> tuple[Path, Path]:
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("Invalid run ID")
    return root / "results/t10" / run_id, root / "checkpoints/t10" / run_id


def train(
    patient: str, repeat: int, schedule: training.Schedule, run_id: str,
    resume: bool = False, root: Path = training.ROOT, device: str = "cpu",
) -> Path:
    """Train from scratch or resume a complete T10 epoch and export D006."""
    output, models = _paths(root, run_id)
    metadata = training._metadata(patient, repeat, schedule, device)
    metadata["method"] = "rl_ma"
    for key in ("controllers", "t10", "patients"):
        path = training.CONFIG / f"{key}.yaml"
        metadata["config"][key] = yaml.safe_load(path.read_text())
    for name in ("scripts/t10_queue.py", "scripts/export_policy.py"):
        metadata["sha256"][name] = hashlib.sha256(
            (training.ROOT / name).read_bytes()
        ).hexdigest()
    info = output / "metadata.json"
    if resume:
        if json.loads(info.read_text()) != metadata or not models.is_dir():
            raise ValueError("Incompatible T10 resume inputs")
    else:
        output.mkdir(parents=True)
        models.mkdir(parents=True)
        info.write_text(json.dumps(metadata, indent=2) + "\n")
    training._event(output, "resuming" if resume else "started")
    try:
        torch.set_num_threads(training.SETTINGS["cpu_threads"])
        agent = training.build_agent(patient, repeat, schedule, device)
        rows = restore_epochs(agent, models, metadata) if resume else []
        agent.training_env = MealTrainingEnv(agent.training_env)
        for epoch in range(len(rows) + 1, schedule.epochs + 1):
            start = time.monotonic()
            row = dict(epoch=epoch, **training.train_epoch(agent))
            row.update(validate(agent, epoch))
            row["epoch_seconds"] = time.monotonic() - start
            save_epoch(agent, models, row, metadata)
            rows.append(row)
            training._event(output, "checkpoint", **row)
        pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
        selection = training.select_checkpoints(rows, models)
        (output / "selection.json").write_text(json.dumps(selection, indent=2))
        selected = models / "selected.pt"
        if not selected.exists():
            index = selection["released"] - 1
            export_policy(models / f"itr_{index}.pt", selected)
    except BaseException as error:
        training._event(output, "failed", error=repr(error))
        raise
    training._event(output, "completed")
    return output


def _controller(snapshot: Path) -> RLMAController:
    return RLMAController(load_checkpoint(snapshot))


def evaluate_selected(
    run_id: str, root: Path = training.ROOT, rollouts: int | None = None,
    days: int | None = None, workers: int | None = None,
) -> Path:
    """Evaluate the D006 policy with T06 on independent test scenarios."""
    output, models = _paths(root, run_id)
    selected = models / "selected.pt"
    metadata = json.loads((output / "metadata.json").read_text())
    selection = json.loads((output / "selection.json").read_text())
    data = selected.read_bytes()
    payload = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    if (metadata["method"] != "rl_ma" or payload["metadata"] != metadata
            or payload["epoch"] != selection["released"]):
        raise ValueError("Inconsistent T10 policy export")
    # Freeze one file per evaluation. Spawned workers receive only its path,
    # avoiding shared Torch storage and giving each rollout a new cooldown.
    with TemporaryDirectory() as temporary:
        snapshot = Path(temporary) / "selected.pt"
        snapshot.write_bytes(data)
        factory = update_wrapper(partial(_controller, snapshot), _controller)
        directory = evaluate(
            "rl_ma", metadata["patient"], seed=metadata["repeat"],
            rollouts=rollouts, days=days, workers=workers,
            output_root=root / "results", controller_factory=factory,
            announce_meals=True,
        )
    record = dict(run_id=run_id, epoch=payload["epoch"],
                  sha256=hashlib.sha256(data).hexdigest())
    (directory / "policy.json").write_text(json.dumps(record, indent=2))
    return directory
