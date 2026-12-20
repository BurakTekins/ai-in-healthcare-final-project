"""Reproducible test-only evaluation for baseline and SAC-GRU controllers."""

import csv
import hashlib
import json
import multiprocessing
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import yaml

from bgp.rlkit.torch.sac.policies import (
    GRUTanhGaussianPolicy, MakeDeterministic,
)
from src.agents.sac_gru import SACGRUController, build_networks
from src.controllers.base import Controller
from src.controllers.basal_bolus import BasalBolusController
from src.controllers.pid import (
    CONFIG_PATH as PID_CONFIG_PATH, PIDController, PIDMAController,
)
from src.env import BGEnv, CONFIG_PATH as ENV_CONFIG_PATH
from src.meals import meal_scenario
from src.metrics import aggregate_metrics, rollout_metrics
from src.seeds import seed_block


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/evaluation.yaml"
METHODS = ("bb", "pid", "pid_ma", "rl_scratch", "rl_trans")
RL_METHODS = ("rl_scratch", "rl_trans")
RAW_COLUMNS = ("step", "time", "cgm", "bg", "insulin", "carbs", "reward")
SUMMARY_COLUMNS = (
    "rollout_id", "mean_risk", "pct_eu", "pct_hypo", "pct_hyper",
    "min_bg", "failure",
)
TIMING_COLUMNS = ("rollout_id", "seed", "sensor_seed", "steps", "seconds")
MINUTES_PER_DAY = 1440
SEEDS_PER_ROLLOUT = 2
Gains = tuple[float, float, float]


def evaluation_settings() -> dict[str, Any]:
    """Read the test budget and local execution settings."""
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def evaluation_seeds(patient: str, seed: int, rollouts: int) -> list[int]:
    """Map a repeat index to disjoint test-only base/sensor seed pairs."""
    if type(rollouts) is not int or rollouts <= 0:
        raise ValueError("Rollouts must be a positive integer")
    block = seed_block("test", patient, seed)
    block.seed_at(SEEDS_PER_ROLLOUT * rollouts - 1)
    return [block.seed_at(SEEDS_PER_ROLLOUT * i) for i in range(rollouts)]


def load_pid_gains(
    path: Path, method: str, patient: str, seed: int,
    gains_run: str | None = None,
) -> Gains:
    """Require one frozen T05 selection with valid validation-seed metadata."""
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row.get("method") == method
            and row.get("patient") == patient
            and row.get("repeat") == str(seed)
            and (gains_run is None or row.get("source_run") == gains_run)
        ]
    if not rows:
        raise ValueError(
            "No selected PID gains match method/patient/repeat/run"
        )
    if len(rows) > 1:
        raise ValueError("Ambiguous PID gains; specify gains_run explicitly")
    row = rows[0]
    gains = tuple(float(row[axis]) for axis in ("kp", "ki", "kd"))
    if not all(np.isfinite(value) and value <= 0 for value in gains):
        raise ValueError("Selected PID gains must be finite and nonpositive")
    with PID_CONFIG_PATH.open(encoding="utf-8") as stream:
        target = yaml.safe_load(stream)["target_glucose"]
    if float(row["setpoint"]) != target:
        raise ValueError(
            "Selected PID setpoint disagrees with controller config"
        )
    validation = seed_block("validation", patient, seed)
    try:
        used = json.loads(row["validation_seeds"])
        if (not isinstance(used, list) or not used
                or len(used) != int(row["validation_rollouts"])):
            raise ValueError("Invalid validation rollout count")
        effective = set()
        for base in used:
            if type(base) is not int:
                raise ValueError("Invalid validation seed type")
            validation.seed_at(base - validation.start)
            validation.seed_at(base + 1 - validation.start)
            if {base, base + 1} & effective:
                raise ValueError("Overlapping validation seed pairs")
            effective.update((base, base + 1))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "PID selection has invalid validation seeds"
        ) from error
    return gains


def load_checkpoint(path: Path) -> SACGRUController:
    """Load a released CPU snapshot or a CPU-mapped policy state dictionary."""
    if path.suffix in (".pkl", ".joblib"):
        payload = joblib.load(path)
    elif path.suffix in (".pt", ".pth"):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    else:
        raise ValueError(
            "Use a .pkl/.joblib snapshot or .pt/.pth policy state"
        )
    policy = payload
    if isinstance(payload, Mapping):
        policy = payload.get("eval_policy")
        if policy is None:
            policy = payload.get("policy")
        if policy is None and payload and all(
            isinstance(value, torch.Tensor) for value in payload.values()
        ):
            policy = payload
    if isinstance(policy, Mapping):
        if not policy or not all(
            isinstance(value, torch.Tensor) for value in policy.values()
        ):
            raise ValueError("Invalid policy state dictionary")
        with ENV_CONFIG_PATH.open(encoding="utf-8") as stream:
            settings = yaml.safe_load(stream)
        history_length = int(
            settings["history_hours"] * 60 / settings["sample_minutes"]
        )
        network, _, _ = build_networks((2, history_length), 1, device="cpu")
        network.load_state_dict(policy, strict=True)
        policy = network
    if isinstance(policy, MakeDeterministic):
        policy = policy.stochastic_policy
    if not isinstance(policy, GRUTanhGaussianPolicy):
        raise ValueError("Checkpoint has no supported SAC-GRU policy")
    policy.to("cpu")
    policy.device = "cpu"
    if policy.features is not None:
        policy.features.to("cpu")
        policy.features.device = "cpu"
    policy.eval()
    return SACGRUController(policy)


def _dump_json(path: Path, record: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def run_rollout(
    controller: Controller, patient: str, seed: int, rollout_id: int,
    days: int, output_path: Path, announce_meals: bool = False,
) -> dict[str, Any]:
    """Write every evaluated step and return metrics separately from timing."""
    if type(rollout_id) is not int or rollout_id < 0:
        raise ValueError("rollout_id must be a nonnegative integer")
    if type(days) is not int or days <= 0:
        raise ValueError("days must be a positive integer")
    base = evaluation_seeds(patient, seed, rollout_id + 1)[-1]
    with ENV_CONFIG_PATH.open(encoding="utf-8") as stream:
        minutes = yaml.safe_load(stream)["sample_minutes"]
    steps = days * MINUTES_PER_DAY // minutes
    if (output_path.exists()
            or output_path.with_suffix(".failure.json").exists()):
        raise FileExistsError(f"Preserve existing rollout: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    try:
        env = BGEnv(patient, base, meal_scenario(patient, base),
                    announce_meals=announce_meals)
        env.set_reward_mode("evaluation")
        obs, info = env.reset()
        expected = {"numpy": base, "scenario": base, "sensor": base + 1}
        if info["seeds"] != expected:
            raise ValueError(
                "Effective simulator seeds violate test allocation"
            )
        controller.reset(info["patient_params"])
        glucose = np.empty(steps)
        with output_path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=RAW_COLUMNS)
            writer.writeheader()
            for step in range(steps):
                dose = controller.act(obs, info)
                obs, reward, _, _, info = env.step(dose)
                glucose[step] = info["bg"]
                writer.writerow({
                    "step": step, "time": info["time"].isoformat(),
                    "cgm": info["cgm"], "bg": info["bg"],
                    "insulin": info["insulin"], "carbs": info["carbs"],
                    "reward": reward,
                })
        summary = {"rollout_id": rollout_id, **rollout_metrics(glucose)}
        return {
            "summary": summary,
            "timing": {"rollout_id": rollout_id, "seed": base,
                       "sensor_seed": base + 1, "steps": steps,
                       "seconds": time.perf_counter() - start},
        }
    except (Exception, KeyboardInterrupt) as error:
        _dump_json(output_path.with_suffix(".failure.json"), {
            "rollout_id": rollout_id, "seed": base,
            "sensor_seed": base + 1,
            "error": f"{type(error).__name__}: {error}",
        })
        raise


def _make_controller(
    method: str, gains: Gains | None, checkpoint: Path | None,
) -> Controller:
    if method == "bb":
        return BasalBolusController()
    if method in ("pid", "pid_ma"):
        if gains is None:
            raise ValueError("PID evaluation requires frozen tuned gains")
        kind = PIDController if method == "pid" else PIDMAController
        return kind(*gains)
    if method in RL_METHODS and checkpoint is not None:
        return load_checkpoint(checkpoint)
    raise ValueError(
        "The selected method requires a supported controller input"
    )


def _run_job(job: dict[str, Any]) -> dict[str, Any]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(job["torch_threads"])
    start = time.perf_counter()
    try:
        factory = job["controller_factory"]
        controller = (factory() if factory is not None else _make_controller(
            job["method"], job["gains"], job["checkpoint"],
        ))
        result = run_rollout(
            controller, job["patient"], job["seed"], job["rollout_id"],
            job["days"], job["output_path"], job["announce_meals"],
        )
        result["timing"]["seconds"] = time.perf_counter() - start
        return result
    finally:
        torch.set_num_threads(previous_threads)


def _fingerprint(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    return {"path": str(resolved),
            "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest()}


def _provenance() -> dict[str, Any]:
    paths = [
        "src/evaluation.py", "scripts/evaluate.py", "src/env.py",
        "src/meals.py", "src/metrics.py", "src/seeds.py",
        "src/controllers/basal_bolus.py", "src/controllers/pid.py",
        "src/agents/sac_gru.py", "uv.lock", "config/evaluation.yaml",
        "config/env.yaml", "config/meals.yaml", "config/metrics.yaml",
        "config/seeds.yaml", "config/controllers.yaml", "config/pid.yaml",
        "config/agent.yaml",
    ]
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "working_tree_status": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ).splitlines(),
        "upstream_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=(ROOT / os.environ["RL4BG_ROOT"]).resolve(), text=True,
        ).strip(),
        "file_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in paths
        },
        "packages": {d.metadata["Name"]: d.version for d in distributions()},
    }


def _write_table(
    path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]],
) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["rollout_id"]))


def evaluate(
    method: str, patient: str, seed: int = 0, rollouts: int | None = None,
    days: int | None = None, workers: int | None = None,
    output_root: Path = ROOT / "results", gains_file: Path | None = None,
    gains_run: str | None = None, checkpoint: Path | None = None,
    controller_factory: Callable[[], Controller] | None = None,
    announce_meals: bool = False,
) -> Path:
    """Evaluate independent rollouts and preserve reproducible metrics."""
    settings = evaluation_settings()
    rollouts = settings["rollouts"] if rollouts is None else rollouts
    days = settings["days"] if days is None else days
    seeds = evaluation_seeds(patient, seed, rollouts)
    if type(days) is not int or days <= 0:
        raise ValueError("days must be a positive integer")
    workers = settings["workers"] if workers is None else workers
    if workers is None:
        workers = min(os.cpu_count() or 1, rollouts)
    if type(workers) is not int or workers <= 0:
        raise ValueError("workers must be a positive integer")
    threads = settings["torch_threads_per_worker"]
    if type(threads) is not int or threads <= 0:
        raise ValueError("torch_threads_per_worker must be a positive integer")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", method):
        raise ValueError("Invalid method name")
    if controller_factory is None and method not in METHODS:
        raise ValueError("Provide a controller_factory for a custom method")
    if controller_factory is not None and (checkpoint is not None
                                           or gains_file is not None):
        raise ValueError(
            "Custom controller inputs must be supplied by its factory"
        )
    if method not in RL_METHODS and checkpoint is not None:
        raise ValueError("A checkpoint is only used by RL methods")
    gains = None
    if method in ("pid", "pid_ma") and controller_factory is None:
        gains_file = gains_file or ROOT / "results/pid_gains.csv"
        gains = load_pid_gains(gains_file, method, patient, seed, gains_run)
    elif gains_file is not None or gains_run is not None:
        raise ValueError("PID gain inputs are only used by PID methods")
    if method in RL_METHODS and controller_factory is None:
        if checkpoint is None:
            raise ValueError("RL evaluation requires a selected checkpoint")
        load_checkpoint(checkpoint)  # Validate before reserving output paths.
    use_announcements = (announce_meals if controller_factory is not None
                         else method in ("bb", "pid_ma"))
    directory = output_root / method / patient / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {
        **_provenance(), "status": "running", "method": method,
        "patient": patient, "repeat": seed, "rollouts": rollouts,
        "days": days, "workers": min(workers, rollouts),
        "torch_threads_per_worker": threads, "test_seeds": seeds,
        "sensor_seeds": [base + 1 for base in seeds],
        "announce_meals": use_announcements, "pid_gains": gains,
        "gains_input": _fingerprint(gains_file) if gains_file else None,
        "gains_run": gains_run,
        "checkpoint_input": _fingerprint(checkpoint) if checkpoint else None,
        "controller_factory": (
            (f"{controller_factory.__module__}."
             f"{controller_factory.__qualname__}")
            if controller_factory is not None else None
        ),
    }
    _dump_json(directory / "run.json", manifest)
    jobs = [{
        "method": method, "patient": patient, "seed": seed,
        "rollout_id": i, "days": days, "gains": gains,
        "checkpoint": checkpoint, "controller_factory": controller_factory,
        "announce_meals": use_announcements, "torch_threads": threads,
        "output_path": directory / "rollouts" / f"rollout_{i:05d}.csv",
    } for i in range(rollouts)]
    rows = []
    timings = []
    errors = []
    start = time.perf_counter()

    def collect(job_id: int, result: dict[str, Any] | Exception) -> None:
        if isinstance(result, Exception):
            errors.append({"rollout_id": job_id,
                           "error": f"{type(result).__name__}: {result}"})
        else:
            rows.append(result["summary"])
            timings.append(result["timing"])

    try:
        if checkpoint is not None:
            frozen = directory / "rollouts" / "inputs" / checkpoint.name
            frozen.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint.open("rb") as source, frozen.open("xb") as target:
                shutil.copyfileobj(source, target)
            if (_fingerprint(frozen)["sha256"]
                    != manifest["checkpoint_input"]["sha256"]):
                raise RuntimeError("Checkpoint changed while freezing input")
            for job in jobs:
                job["checkpoint"] = frozen
            manifest["frozen_checkpoint"] = str(frozen.relative_to(directory))
            _dump_json(directory / "run.json", manifest)
        if workers == 1:
            for job in jobs:
                try:
                    collect(job["rollout_id"], _run_job(job))
                except Exception as error:
                    collect(job["rollout_id"], error)
        else:
            with ProcessPoolExecutor(
                max_workers=min(workers, rollouts),
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                futures = {pool.submit(_run_job, job): job["rollout_id"]
                           for job in jobs}
                for future in as_completed(futures):
                    try:
                        collect(futures[future], future.result())
                    except Exception as error:
                        collect(futures[future], error)
        if errors:
            raise RuntimeError(f"Evaluation failed for {len(errors)} rollouts")
        _write_table(directory / "summary.csv", SUMMARY_COLUMNS, rows)
        _dump_json(directory / "aggregate.json", aggregate_metrics(rows))
        manifest["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt)
            else "failed", error=f"{type(error).__name__}: {error}",
        )
        _write_table(directory / "partial_summary.csv", SUMMARY_COLUMNS, rows)
        raise
    finally:
        _write_table(directory / "timings.csv", TIMING_COLUMNS, timings)
        manifest.update(
            errors=errors, wall_seconds=time.perf_counter() - start
        )
        _dump_json(directory / "run.json", manifest)
    return directory
