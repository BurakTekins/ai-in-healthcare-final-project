"""Run the T07 adult training check with the released online SAC schedule."""

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback
from typing import Any

import numpy as np
import torch
import yaml
from bgp.rl.reward_functions import magni_reward
from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv

from src.agents.sac_gru import SACGRU, SACGRUController, build_algorithm
from src.env import BGEnv
from src.metrics import rollout_metrics
from src.seeds import seed_block


ROOT = Path(__file__).resolve().parents[1]


def _config(name: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / "config" / name).read_text(encoding="utf-8"))


PILOT = _config("t07_pilot.yaml")
PATIENT = PILOT["patient"]
TRAIN = seed_block("training", PATIENT, PILOT["repeat"])
VALID = seed_block("validation", PATIENT, PILOT["repeat"])


class _TrainingEnv(DeepSACT1DEnv):
    """Guard both upstream increments before every automatic reset."""

    def reset(self) -> np.ndarray:
        index = self.seeds["scenario"] - TRAIN.start
        expected = TRAIN.seed_at(index + 1)
        sensor = TRAIN.seed_at(index + 2)
        obs = super().reset()
        if set(self.seeds.values()) != {expected} or self.env.sensor.seed != sensor:
            raise RuntimeError("Unexpected training seed after reset")
        return obs

    def step(self, action: np.ndarray) -> tuple:
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite training action")
        return super().step(action)


def build_pilot() -> SACGRU:
    """Construct a CPU agent with the released training environment."""
    settings = _config("env.yaml")
    seed = TRAIN.seed_at(0)
    TRAIN.seed_at(1)
    torch.manual_seed(seed)
    env = _TrainingEnv(
        reward_fun=magni_reward,
        source_dir=str(Path(os.environ["RL4BG_ROOT"]).resolve()),
        patient_name=PATIENT,
        seeds=dict.fromkeys(("numpy", "sensor", "scenario"), seed),
        reset_lim={"lower_lim": settings["lower_bg_limit"],
                   "upper_lim": settings["upper_bg_limit"]},
        n_hours=settings["history_hours"],
        hist_init=True, bw_meals=True, harrison_benedict=True,
        meal_duration=settings["meal_duration_minutes"],
        action_cap=None, action_scale="basal", action_bias=0,
        basal_scaling=settings["basal_scaling"],
        update_seed_on_reset=True,
        termination_penalty=settings["training_penalty"],
    )
    agent = build_algorithm(
        env, num_epochs=PILOT["epochs"],
        num_steps_per_epoch=PILOT["training_steps"],
        num_steps_per_eval=PILOT["validation_steps"],
        validation_seed_offset=VALID.seed_at(0) - seed,
    )
    agent.to("cpu")
    agent.training_mode(False)
    torch.manual_seed(seed)
    return agent


def validate(agent: SACGRU, epoch: int, steps: int) -> dict[str, Any]:
    """Measure deterministic full-horizon risk on a fresh validation seed."""
    seed = VALID.seed_at(epoch)
    sensor = VALID.seed_at(epoch + 1)
    env = BGEnv(PATIENT, seed, None)
    env.set_reward_mode("evaluation")
    obs, info = env.reset()
    if info["seeds"] != dict(numpy=seed, scenario=seed, sensor=sensor):
        raise RuntimeError("Unexpected validation seeds")
    controller = SACGRUController(agent.policy)
    controller.reset(info["patient_params"])
    readings = []
    total = 0.0
    for _ in range(steps):
        obs, reward, _, _, info = env.step(controller.act(obs, info))
        readings.append(info["bg"])
        total += reward
    return dict(
        epoch=epoch, validation_seed=seed, sensor_seed=sensor, steps=steps,
        training_seed=agent.training_env.seeds["scenario"],
        updates=agent._n_train_steps_total, mean_return=total / steps,
        max_bg=max(readings), **rollout_metrics(readings),
    )


def _revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=path, text=True
    ).strip()


def _metadata() -> dict[str, Any]:
    upstream = Path(os.environ["RL4BG_ROOT"]).resolve()
    files = [*ROOT.glob("src/**/*.py"), *ROOT.glob("config/*.yaml"),
             Path(__file__).resolve(), ROOT / "uv.lock"]
    return dict(
        revision=_revision(ROOT), upstream=_revision(upstream),
        python=platform.python_version(), platform=platform.platform(),
        torch=torch.__version__, numpy=np.__version__,
        settings=PILOT, training_base=TRAIN.start, validation_base=VALID.start,
        sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(files)},
    )


def main() -> None:
    """Preserve each attempt and log validation before and after training."""
    torch.set_num_threads(PILOT["cpu_threads"])
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "results" / "t07_pilot" / run
    output.mkdir(parents=True)
    print(output, flush=True)
    status = output / "status.txt"
    status.write_text("running\n", encoding="utf-8")
    start = time.monotonic()
    try:
        (output / "metadata.json").write_text(
            json.dumps(_metadata(), indent=2) + "\n", encoding="utf-8"
        )
        agent = build_pilot()
        for epoch in range(agent.num_epochs + 1):
            if epoch:
                agent._exploration_paths = []
                agent.need_to_update_eval_statistics = True
                obs = agent._start_new_rollout()
                for step in range(1, agent.num_env_steps_per_epoch + 1):
                    obs = agent._take_step_in_env(obs)
                    agent._try_to_train()
                    if step % 240 == 0:
                        print(epoch, step, agent._n_train_steps_total,
                              round(time.monotonic() - start, 1), flush=True)
            row = validate(agent, epoch, agent.num_steps_per_eval)
            row["elapsed_seconds"] = round(time.monotonic() - start, 3)
            with (output / "validation.csv").open(
                "a", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                if epoch == 0:
                    writer.writeheader()
                writer.writerow(row)
            print(row, flush=True)
    except BaseException:
        status.write_text("failed\n" + traceback.format_exc(), encoding="utf-8")
        raise
    status.write_text("completed\n", encoding="utf-8")


if __name__ == "__main__":
    main()
