"""T08 online RL-Scratch training, validation and checkpoint selection."""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time
from types import SimpleNamespace
from typing import Any

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import torch
import yaml

from bgp.rl.rlkit_platform import get_best_itr
from bgp.rl.reward_functions import magni_reward
from bgp.rlkit.torch.sac.policies import GRUTanhGaussianPolicy
from bgp.simglucose.analysis.risk import magni_risk_index
from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv

from src.agents.sac_gru import SACGRU, SACGRUController, build_algorithm
from src.checkpoints import restore_epochs, save_epoch
from src.env import BGEnv
from src.metrics import rollout_metrics
from src.seeds import SeedBlock, seed_block


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
SETTINGS = yaml.safe_load((CONFIG / "training.yaml").read_text())
ENV = yaml.safe_load((CONFIG / "env.yaml").read_text())


@dataclass(frozen=True)
class Schedule:
    """Use full D008 horizons for all CLI runs."""

    epochs: int = SETTINGS["epochs"]
    training_steps: int = SETTINGS["training_steps"]
    validation_steps: int = SETTINGS["validation_steps"]

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in asdict(self).values()):
            raise ValueError("Epoch and step counts must be positive integers")


def select_checkpoints(rows: list[dict], directory: Path) -> dict:
    """Run the pinned selector on real zero-based files and report epochs."""
    if not rows:
        raise ValueError("No validation history")
    frame = pd.DataFrame(rows)
    if list(frame.epoch) != list(range(1, len(rows) + 1)):
        raise ValueError("Expected consecutive epochs starting at one")
    for index in frame.index:
        if not (directory / f"itr_{index}.pt").is_file():
            raise FileNotFoundError(directory / f"itr_{index}.pt")
    progress = frame.rename(columns={
        "validation_steps": "GLen", "mean_return": "Test Rewards Mean",
        "min_bg": "MinBG", "max_bg": "MaxBG",
    })
    progress.to_csv(directory / "progress.csv", index=False)
    index = get_best_itr({"log_dir": str(directory)})
    lower = SETTINGS["strict_lower"]
    upper = SETTINGS["strict_upper"]
    longest = frame[frame.validation_steps == frame.validation_steps.max()]
    best_floor = float(longest.min_bg.max())
    fallback = best_floor < lower
    threshold = (best_floor * SETTINGS["fallback_fraction"]
                 if fallback else lower)
    strict = frame[(frame.min_bg >= lower) & (frame.max_bg <= upper)]
    return {
        "released": int(frame.at[index, "epoch"]),
        "threshold": threshold,
        "fallback": fallback,
        "final": int(frame.epoch.iloc[-1]),
        "minimum_risk": int(frame.at[frame.mean_risk.idxmin(), "epoch"]),
        "strict": None if strict.empty else int(
            strict.at[strict.mean_risk.idxmin(), "epoch"]
        ),
    }


class _TrainingEnv(DeepSACT1DEnv):
    """Guard D009 before the scenario and sensor increments."""

    block: SeedBlock

    def reset(self) -> np.ndarray:
        index = self.seeds["scenario"] - self.block.start
        expected = self.block.seed_at(index + 1)
        sensor = self.block.seed_at(index + 2)
        if set(self.seeds.values()) != {self.block.seed_at(index)}:
            raise ValueError("Inconsistent training seeds")
        obs = super().reset()
        if (set(self.seeds.values()) != {expected}
                or self.env.sensor.seed != sensor):
            raise RuntimeError("Unexpected training seeds after reset")
        return obs

    def step(self, action: np.ndarray) -> tuple:
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite training action")
        result = super().step(action)
        self.last_reward = float(result[1])
        self.last_bg = float(self.env.BG_hist[-1])
        if not np.isfinite([self.last_reward, self.last_bg]).all():
            raise ValueError("Nonfinite simulator output")
        return result


class RolloutPolicy:
    """Run the released policy and transfer only the action to the simulator."""

    def __init__(self, policy: GRUTanhGaussianPolicy) -> None:
        self.policy = policy

    def reset(self) -> None:
        """Forward the upstream episode reset."""
        self.policy.reset()

    def set_num_steps_total(self, steps: int) -> None:
        """Keep the exploration counter in sync."""
        self.policy.set_num_steps_total(steps)

    def eval(self) -> None:
        """Avoid recursively switching an already evaluated model."""
        if self.policy.training:
            self.policy.eval()

    @torch.inference_mode()
    def get_action(
        self, observation: np.ndarray, deterministic: bool = False
    ) -> tuple[np.ndarray, dict]:
        """Preserve policy sampling and avoid copying unused outputs."""
        history = torch.from_numpy(np.asarray(observation, dtype=np.float32))
        batch = history.unsqueeze(0).to(self.policy.device, non_blocking=True)
        action = self.policy(batch, deterministic=deterministic)[0]
        return action[0].cpu().numpy(), {}


def build_agent(
    patient: str, repeat: int, schedule: Schedule, device: str = "cpu"
) -> SACGRU:
    """Build the T07 agent with distinct D009 training and validation seeds."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    train = seed_block("training", patient, repeat)
    valid = seed_block("validation", patient, repeat)
    seed = train.seed_at(0)
    train.seed_at(1)
    valid.seed_at(schedule.epochs + 1)
    random.seed(seed)
    torch.manual_seed(seed)
    env = _TrainingEnv(
        reward_fun=magni_reward,
        source_dir=str(Path(os.environ["RL4BG_ROOT"]).resolve()),
        patient_name=patient,
        seeds=dict.fromkeys(("numpy", "sensor", "scenario"), seed),
        reset_lim={"lower_lim": ENV["lower_bg_limit"],
                   "upper_lim": ENV["upper_bg_limit"]},
        n_hours=ENV["history_hours"],
        hist_init=True, bw_meals=True, harrison_benedict=True,
        meal_duration=ENV["meal_duration_minutes"],
        action_cap=None, action_scale="basal", action_bias=0,
        basal_scaling=ENV["basal_scaling"],
        update_seed_on_reset=True,
        termination_penalty=ENV["training_penalty"],
    )
    env.block = train
    agent = build_algorithm(
        env, num_epochs=schedule.epochs,
        device=device,
        num_steps_per_epoch=schedule.training_steps,
        num_steps_per_eval=schedule.validation_steps,
        validation_seed_offset=valid.seed_at(0) - seed,
    )
    agent.env.block = valid
    agent.to(device)
    if device == "cuda":
        agent.exploration_policy = RolloutPolicy(agent.policy)
        # SAC detaches the TD target and updates this network by interpolation.
        agent.target_vf.requires_grad_(False)
    agent.training_mode(False)
    torch.manual_seed(seed)
    return agent


def cache_simulator_parameters(env: DeepSACT1DEnv) -> None:
    """Cache constant patient and pump fields after RL4BG initialization."""
    patient = env.env.patient
    pump = env.env.pump
    # The pinned solver reads patient fields as attributes and pump
    # fields by key. Keep the exact scalar objects from the original rows.
    if isinstance(patient._params, pd.Series):
        patient._params = SimpleNamespace(**dict(patient._params.items()))
    if isinstance(pump._params, pd.Series):
        pump._params = dict(pump._params.items())


@contextmanager
def policy_action_gradients(agent: SACGRU) -> Iterator[None]:
    """Keep dQ/da for policy learning without accumulating unused Q gradients."""
    frozen = False

    def before(critic: torch.nn.Module, inputs: tuple) -> None:
        nonlocal frozen
        # Replay actions are constants. Only policy actions carry gradients.
        # Keep the original gradients when RL4BG records diagnostics.
        if (not agent.need_to_update_eval_statistics
                and len(inputs) == 2 and inputs[1].requires_grad):
            critic.requires_grad_(False)
            frozen = True

    def after(critic: torch.nn.Module, inputs: tuple, output: Any) -> None:
        nonlocal frozen
        if frozen:
            critic.requires_grad_(True)
            frozen = False

    pre = agent.qf.register_forward_pre_hook(before)
    post = agent.qf.register_forward_hook(after, always_call=True)
    try:
        yield
    finally:
        pre.remove()
        post.remove()


def trajectory_metrics(readings: list[float]) -> dict:
    """Retain finite simulator undershoots outside T03's input domain."""
    values = np.asarray(readings, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty sequence of finite readings")
    negative = int(np.count_nonzero(values < 0))
    if not negative:
        return dict(negative_steps=0, **rollout_metrics(values))

    # The pinned risk function applies D011 inside the logarithm only.
    limits = yaml.safe_load((CONFIG / "metrics.yaml").read_text())
    hypo = values < limits["euglycemic_low"]
    hyper = values > limits["euglycemic_high"]
    minimum = float(values.min())
    return dict(
        negative_steps=negative, min_bg=minimum,
        failure=minimum < limits["failure_limit"],
        mean_risk=float(np.mean([magni_risk_index([v]) for v in values])),
        pct_eu=100.0 * float((~hypo & ~hyper).mean()),
        pct_hypo=100.0 * float(hypo.mean()),
        pct_hyper=100.0 * float(hyper.mean()),
    )


def train_epoch(agent: SACGRU) -> dict:
    """Count online steps including terminal transitions across resets."""
    agent._exploration_paths = []
    agent.need_to_update_eval_statistics = True
    obs = agent._start_new_rollout()
    env = agent.training_env
    cache_simulator_parameters(env)
    first_seed = env.seeds["scenario"]
    readings = []
    total = 0.0
    gradients = (policy_action_gradients(agent) if agent.log_alpha.is_cuda
                 else nullcontext())
    with gradients:
        for _ in range(agent.num_env_steps_per_epoch):
            with torch.no_grad():
                obs = agent._take_step_in_env(obs)
            readings.append(env.last_bg)
            total += env.last_reward
            agent._try_to_train()
    metrics = trajectory_metrics(readings)
    return dict(
        training_steps=len(readings), training_first_seed=first_seed,
        training_seed=env.seeds["scenario"],
        training_sensor=env.env.sensor.seed,
        updates=agent._n_train_steps_total,
        training_return=total / len(readings),
        training_risk=metrics["mean_risk"],
        training_negative_steps=metrics["negative_steps"],
        training_min_bg=metrics["min_bg"],
    )


@torch.inference_mode()
def validate(agent: SACGRU, epoch: int) -> dict:
    """Evaluate a fresh D009 scenario for the D008 validation horizon."""
    block = agent.env.block
    seed = block.seed_at(epoch)
    sensor = block.seed_at(epoch + 1)
    env = BGEnv(agent.training_env.patient_name, seed, None)
    env.set_reward_mode("evaluation")
    obs, info = env.reset()
    cache_simulator_parameters(env.upstream)
    if info["seeds"] != dict(numpy=seed, scenario=seed, sensor=sensor):
        raise RuntimeError("Unexpected validation seeds")
    controller = SACGRUController(agent.exploration_policy)
    controller.reset(info["patient_params"])
    readings = []
    total = 0.0
    for _ in range(agent.num_steps_per_eval):
        obs, reward, _, _, info = env.step(controller.act(obs, info))
        readings.append(info["bg"])
        total += reward
    return dict(
        validation_seed=seed, validation_sensor=sensor,
        validation_steps=len(readings), mean_return=total / len(readings),
        max_bg=max(readings), **trajectory_metrics(readings),
    )


def _revision(directory: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=directory, text=True
    ).strip()


def _metadata(
    patient: str, repeat: int, schedule: Schedule, device: str
) -> dict:
    upstream = Path(os.environ["RL4BG_ROOT"]).resolve()
    files = [*ROOT.glob("src/**/*.py"), ROOT / "scripts/train.py",
             ROOT / "uv.lock"]
    configs = {name: yaml.safe_load((CONFIG / f"{name}.yaml").read_text())
               for name in ("training", "agent", "env", "seeds", "metrics")}
    hardware = {"device": device}
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        hardware.update(
            gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            driver=subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version",
                 "--format=csv,noheader"], text=True
            ).strip(),
        )
    return dict(
        hardware=hardware,
        patient=patient, repeat=repeat, method="rl_scratch",
        revision=_revision(ROOT), upstream=_revision(upstream),
        python=platform.python_version(), platform=platform.platform(),
        numpy=np.__version__, torch=str(torch.__version__),
        config=configs, schedule=asdict(schedule),
        training=asdict(seed_block("training", patient, repeat)),
        validation=asdict(seed_block("validation", patient, repeat)),
        sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)
        },
    )


def plot_curves(rows: list[dict], patient: str, path: Path) -> None:
    """Plot observed training and validation risks without smoothing."""
    frame = pd.DataFrame(rows)
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    ax = figure.subplots()
    ax.set_title(f"RL-Scratch  /  {patient}", loc="left", weight="bold")
    for label, key, color in [
        ("Training", "training_risk", "#12645f"),
        ("Validation", "mean_risk", "#b64420"),
    ]:
        ax.plot(frame.epoch, frame[key], color=color, label=label,
                marker="o" if len(frame) < 20 else None)
    ax.set(xlabel="Epoch", ylabel="Mean Magni risk", ylim=(0, None))
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    figure.savefig(path, dpi=160)


def _publish(
    rows: list[dict], output: Path, models: Path, patient: str
) -> None:
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    selection = select_checkpoints(rows, models)
    (output / "selection.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    plot_curves(rows, patient, output / "figure5a.png")


def _event(output: Path, status: str, **values: Any) -> None:
    record = dict(time=datetime.now(timezone.utc).isoformat(),
                  status=status, **values)
    with (output / "attempts.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    print(record, flush=True)


def run_training(
    patient: str, repeat: int, schedule: Schedule, run_id: str,
    resume: bool = False, root: Path = ROOT, device: str = "cpu",
) -> Path:
    """Train one repeat and recover only from complete epoch boundaries."""
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("Invalid run ID")
    output = root / "results/t08" / run_id
    models = root / "checkpoints/t08" / run_id
    info = output / "metadata.json"
    metadata = _metadata(patient, repeat, schedule, device)
    if resume:
        if json.loads(info.read_text()) != metadata:
            raise ValueError("Run settings, environment or revision changed")
        if not models.is_dir():
            raise FileNotFoundError(models)
    else:
        output.mkdir(parents=True)
        models.mkdir(parents=True)
        info.write_text(json.dumps(metadata, indent=2) + "\n",
                        encoding="utf-8")
    started = time.monotonic()
    _event(output, "resuming" if resume else "started")
    try:
        torch.set_num_threads(SETTINGS["cpu_threads"])
        agent = build_agent(patient, repeat, schedule, device)
        rows = restore_epochs(agent, models, metadata) if resume else []
        if rows:
            _publish(rows, output, models, patient)
        for epoch in range(len(rows) + 1, schedule.epochs + 1):
            start = time.monotonic()
            row = dict(epoch=epoch, **train_epoch(agent))
            row.update(validate(agent, epoch))
            row["epoch_seconds"] = time.monotonic() - start
            save_epoch(agent, models, row, metadata)
            rows.append(row)
            _publish(rows, output, models, patient)
            _event(output, "checkpoint", **row)
    except BaseException as error:
        _event(output, "failed", error=repr(error),
               elapsed_seconds=time.monotonic() - started)
        raise
    _event(output, "completed", elapsed_seconds=time.monotonic() - started)
    return output
