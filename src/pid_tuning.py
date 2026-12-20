"""Validation-only PID search with explicit provenance and bounded seeds."""

import csv
import hashlib
import itertools
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from src.controllers.pid import CONFIG_PATH, PIDController, PIDMAController
from src.env import BGEnv, CONFIG_PATH as ENV_CONFIG_PATH
from src.meals import meal_scenario
from src.metrics import rollout_metrics
from src.seeds import seed_block


ROOT = Path(__file__).resolve().parents[1]
AXES = ("kp", "ki", "kd")
METHODS = {"pid": PIDController, "pid_ma": PIDMAController}
MINUTES_PER_DAY = 1440
SEEDS_PER_ROLLOUT = 2  # BGEnv uses the base seed and sensor base + 1.
PAPER_GAINS_PATH = ROOT / "config/pid_paper_gains.csv"
Gains = tuple[float, float, float]


def load_search_settings() -> dict[str, Any]:
    """Read the owner-approved search settings from project configuration."""
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)["search"]
    _validate_search(settings)
    return settings


def _validate_search(settings: Mapping[str, Any]) -> None:
    for key in ("rounds", "validation_rollouts", "days"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    points = settings["refinement_points"]
    if type(points) is not int or points < 3 or points % 2 == 0:
        raise ValueError("refinement_points must be odd and at least three")
    width = settings["initial_log10_half_width"]
    divisor = settings["log10_width_divisor"]
    if not np.isfinite(width) or width <= 0:
        raise ValueError("The log10 refinement half-width must be positive")
    if not np.isfinite(divisor) or divisor <= 1:
        raise ValueError("The log10 width divisor must exceed one")
    if set(settings["initial_grid"]) != set(AXES):
        raise ValueError("The initial grid must define kp, ki and kd")
    for axis in AXES:
        values = np.asarray(settings["initial_grid"][axis], dtype=float)
        if (values.ndim != 1 or values.size == 0
                or not np.isfinite(values).all() or (values >= 0).any()):
            raise ValueError("Search grids require finite negative gains")


def validation_seeds(patient: str, repeat: int, rollouts: int) -> list[int]:
    """Allocate validation-only base/sensor pairs for matched candidates."""
    if type(rollouts) is not int or rollouts <= 0:
        raise ValueError("Validation rollout count must be a positive integer")
    block = seed_block("validation", patient, repeat)
    block.seed_at(SEEDS_PER_ROLLOUT * rollouts - 1)
    return [block.seed_at(SEEDS_PER_ROLLOUT * i) for i in range(rollouts)]


def refine_grid(
    gains: Gains, refinement: int, settings: Mapping[str, Any]
) -> dict[str, list[float]]:
    """Narrow a negative logarithmic grid around each best-so-far gain."""
    _validate_search(settings)
    if type(refinement) is not int or refinement < 0:
        raise ValueError("Refinement index must be a nonnegative integer")
    width = (settings["initial_log10_half_width"]
             / settings["log10_width_divisor"] ** refinement)
    points = settings["refinement_points"]
    grid = {}
    for axis, center in zip(AXES, gains, strict=True):
        if not np.isfinite(center) or center >= 0:
            raise ValueError("Refinement requires finite negative gains")
        exponent = np.log10(-center)
        values = -np.logspace(exponent - width, exponent + width, points)
        values[points // 2] = center
        if not np.isfinite(values).all() or (values >= 0).any():
            raise ValueError("Refined gains exceed floating-point limits")
        grid[axis] = values.tolist()
    return grid


def _validation_rollout(
    method: str, patient: str, repeat: int, gains: Gains, seed: int, days: int
) -> dict[str, Any]:
    """Score true glucose across a full validation horizon, never test data."""
    if method not in METHODS:
        raise ValueError(f"Unknown PID method: {method}")
    if type(days) is not int or days <= 0:
        raise ValueError("Validation days must be a positive integer")
    block = seed_block("validation", patient, repeat)
    if type(seed) is not int:
        raise ValueError("Validation seed must be an integer")
    block.seed_at(seed - block.start)
    block.seed_at(seed + 1 - block.start)
    start = time.perf_counter()
    env = BGEnv(patient, seed, meal_scenario(patient, seed),
                announce_meals=method == "pid_ma")
    env.set_reward_mode("evaluation")
    obs, info = env.reset()
    expected_seeds = {"numpy": seed, "scenario": seed, "sensor": seed + 1}
    if info["seeds"] != expected_seeds:
        raise ValueError(
            "Effective simulator seeds differ from the allocation"
        )
    controller = METHODS[method](*gains)
    controller.reset(info["patient_params"])
    with ENV_CONFIG_PATH.open(encoding="utf-8") as stream:
        minutes = yaml.safe_load(stream)["sample_minutes"]
    steps = days * MINUTES_PER_DAY // minutes
    glucose = np.empty(steps)
    for step in range(steps):
        obs, _, _, _, info = env.step(controller.act(obs, info))
        glucose[step] = info["bg"]
    return {
        **rollout_metrics(glucose), "seed": seed, "sensor_seed": seed + 1,
        "steps": steps, "seconds": time.perf_counter() - start,
    }


def compare_with_paper(
    method: str, patient: str, gains: Gains
) -> list[dict[str, Any]]:
    """Compare coefficients with Fox et al. Tables 4/5, not outcomes."""
    reference = pd.read_csv(PAPER_GAINS_PATH)
    match = reference[
        (reference["method"] == method) & (reference["patient"] == patient)
    ]
    if len(match) != 1:
        raise ValueError("Expected one paper gain row for the method/patient")
    row = match.iloc[0]
    return [{
        "method": method, "patient": patient, "axis": axis,
        "table": int(row["table"]), "tuned_gain": gain,
        "paper_gain": float(row[axis]), "difference": gain - row[axis],
        "ratio": gain / row[axis],
    } for axis, gain in zip(AXES, gains, strict=True)]


def _write_json(path: Path, values: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _record_csv(path: Path, record: Mapping[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def provenance() -> dict[str, Any]:
    """Record code, environment and inputs without reading local secrets."""
    paths = [
        "src/controllers/pid.py", "src/controllers/basal_bolus.py",
        "src/pid_tuning.py", "src/env.py", "src/meals.py", "src/metrics.py",
        "src/seeds.py", "scripts/tune_pid.py", "uv.lock",
        "config/pid.yaml", "config/pid_paper_gains.csv",
        "config/controllers.yaml", "config/env.yaml", "config/seeds.yaml",
        "config/meals.yaml", "config/metrics.yaml",
    ]
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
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


def search_gains(
    method: str, patient: str, repeat: int = 0,
    output_dir: Path | None = None, settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Search on paired validation seeds and retain partial persistent runs."""
    if method not in METHODS:
        raise ValueError(f"Unknown PID method: {method}")
    settings = dict(load_search_settings() if settings is None else settings)
    _validate_search(settings)
    seeds = validation_seeds(patient, repeat, settings["validation_rollouts"])
    grid = settings["initial_grid"]
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        setpoint = yaml.safe_load(stream)["target_glucose"]
    manifest = {
        "status": "running", "method": method, "patient": patient,
        "repeat": repeat, "settings": settings, "validation_seeds": seeds,
        "setpoint": setpoint,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=False)
        manifest.update(provenance())
        _write_json(output_dir / "run.json", manifest)
    best: Gains | None = None
    best_score = float("inf")
    try:
        for round_index in range(settings["rounds"]):
            for gains in itertools.product(*(grid[axis] for axis in AXES)):
                risks = []
                for rollout_id, seed in enumerate(seeds):
                    manifest["active_candidate"] = {
                        "round": round_index, **dict(zip(AXES, gains)),
                        "rollout_id": rollout_id, "seed": seed,
                    }
                    metrics = _validation_rollout(
                        method, patient, repeat, gains, seed, settings["days"]
                    )
                    risk = float(metrics["mean_risk"])
                    if not np.isfinite(risk) or risk < 0:
                        raise ValueError(
                            "Validation risk must be finite and nonnegative"
                        )
                    risks.append(risk)
                    if output_dir is not None:
                        _record_csv(output_dir / "rollouts.csv", {
                            "round": round_index, **dict(zip(AXES, gains)),
                            "rollout_id": rollout_id, "seed": seed, **metrics,
                        })
                score = float(np.median(risks))
                if output_dir is not None:
                    _record_csv(output_dir / "candidates.csv", {
                        "round": round_index, **dict(zip(AXES, gains)),
                        "validation_median_risk": score,
                    })
                if score < best_score:
                    best, best_score = gains, score
            if best is None:
                raise RuntimeError("No valid PID candidate was evaluated")
            if round_index + 1 < settings["rounds"]:
                grid = refine_grid(best, round_index, settings)
        if best is None:
            raise RuntimeError("No valid PID candidate was evaluated")
        result = {
            "method": method, "patient": patient, "repeat": repeat,
            **dict(zip(AXES, best)), "setpoint": setpoint,
            "validation_median_risk": best_score,
            "validation_rollouts": len(seeds), "validation_seeds": seeds,
            "days": settings["days"], "search_rounds": settings["rounds"],
        }
        if output_dir is not None:
            for row in compare_with_paper(method, patient, best):
                _record_csv(output_dir / "paper_comparison.csv", row)
            manifest.pop("active_candidate", None)
            manifest.update(status="complete", selected=result)
            _write_json(output_dir / "run.json", manifest)
        return result
    except (Exception, KeyboardInterrupt) as error:
        if output_dir is not None:
            manifest.update(
                status="interrupted" if isinstance(error, KeyboardInterrupt)
                else "failed",
                error=f"{type(error).__name__}: {error}",
            )
            _write_json(output_dir / "run.json", manifest)
        raise
