"""Run the six D015 PID-MA validation searches for the T10 comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import yaml

from scripts.tune_pid import append_selected_gains
from src.controllers.pid import CONFIG_PATH, PIDMAController
from src.env import BGEnv
from src.meals import meal_scenario
from src.metrics import ROLLOUT_COLUMNS
from src.pid_tuning import (
    AXES, MINUTES_PER_DAY, ROOT, Gains, _record_csv, _write_json,
    compare_with_paper, load_search_settings, provenance, refine_grid,
    validation_seeds,
)
from src.training import cache_simulator_parameters, trajectory_metrics


SETTINGS = load_search_settings()
REPEAT = yaml.safe_load((ROOT / "config/t10.yaml").read_text())["repeat"]
GROUPS = yaml.safe_load((ROOT / "config/patients.yaml").read_text())["groups"]
TARGETS = [p for group in GROUPS.values() for p in group["targets"]]
TABLE = ROOT / "results/pid_ma_gains.csv"
COUNT = SETTINGS["validation_rollouts"]
SETPOINT = yaml.safe_load(CONFIG_PATH.read_text())["target_glucose"]


def rollout(job: tuple[str, Gains, int, int]) -> dict:
    """Use fresh T05 PID-MA state and retain complete finite undershoots."""
    patient, gains, seed, days = job
    if patient not in TARGETS or seed not in validation_seeds(patient, REPEAT, COUNT):
        raise ValueError("Invalid target or validation seed")
    start = perf_counter()
    env = BGEnv(patient, seed, meal_scenario(patient, seed), announce_meals=True)
    env.set_reward_mode("evaluation")
    obs, info = env.reset()
    if info["seeds"] != dict(numpy=seed, scenario=seed, sensor=seed + 1):
        raise ValueError("Unexpected simulator seeds")
    cache_simulator_parameters(env.upstream)
    controller = PIDMAController(*gains)
    controller.reset(info["patient_params"])
    steps = days * MINUTES_PER_DAY // env.settings["sample_minutes"]
    bg = []
    for _ in range(steps):
        obs, _, _, _, info = env.step(controller.act(obs, info))
        bg.append(info["bg"])
    metrics = trajectory_metrics(bg)
    return dict(seed=seed, sensor_seed=seed + 1, steps=steps,
                negative_steps=metrics["negative_steps"],
                **{k: metrics[k] for k in ROLLOUT_COLUMNS},
                seconds=perf_counter() - start)


def score(rows: list[dict], seeds: list[int]) -> float:
    """Take the median over exactly the D015 paired validation scenarios."""
    if len(rows) != COUNT or len(seeds) != COUNT:
        raise ValueError("Incomplete validation set")
    for row, seed in zip(rows, seeds, strict=True):
        risk = row["mean_risk"]
        if (row["seed"] != seed or row["sensor_seed"] != seed + 1
                or not np.isfinite(risk) or risk < 0):
            raise ValueError("Invalid validation result")
    return float(median(r["mean_risk"] for r in rows))


def tune(patient: str, directory: Path, pool: ProcessPoolExecutor) -> None:
    """Visit the original T05 grid in order and keep the earliest minimum."""
    directory.mkdir(parents=True, exist_ok=False)
    seeds = validation_seeds(patient, REPEAT, COUNT)
    meta = provenance()
    for name in ("scripts/t10_pid_ma.py", "src/training.py",
                 "config/patients.yaml", "config/t10.yaml"):
        content = (ROOT / name).read_bytes()
        meta["file_sha256"][name] = hashlib.sha256(content).hexdigest()
    meta.update(status="running", method="pid_ma", patient=patient, repeat=REPEAT,
                validation_seeds=seeds, settings=SETTINGS, setpoint=SETPOINT)
    manifest = directory / "run.json"
    _write_json(manifest, meta)
    best_risk = float("inf")
    grid = SETTINGS["initial_grid"]
    try:
        for index in range(SETTINGS["rounds"]):
            candidates = list(product(*(grid[k] for k in AXES)))
            jobs = [(patient, g, s, SETTINGS["days"]) for g in candidates for s in seeds]
            results = pool.map(rollout, jobs)
            for gains in candidates:
                key = dict(round=index, **dict(zip(AXES, gains, strict=True)))
                rows = []
                for i in range(COUNT):
                    row = next(results)
                    _record_csv(directory / "rollouts.csv",
                                dict(**key, rollout_id=i, **row))
                    rows.append(row)
                risk = score(rows, seeds)
                _record_csv(directory / "candidates.csv",
                            dict(**key, validation_median_risk=risk))
                if risk < best_risk:
                    best_risk, best = risk, gains
            print(patient, index, best_risk, flush=True)
            if index + 1 < SETTINGS["rounds"]:
                grid = refine_grid(best, index, SETTINGS)
        selected = dict(method="pid_ma", patient=patient, repeat=REPEAT,
                        **dict(zip(AXES, best, strict=True)), setpoint=SETPOINT,
                        validation_median_risk=best_risk, validation_rollouts=COUNT,
                        validation_seeds=seeds, days=SETTINGS["days"],
                        search_rounds=SETTINGS["rounds"])
        for row in compare_with_paper("pid_ma", patient, best):
            _record_csv(directory / "paper_comparison.csv", row)
        append_selected_gains(selected, TABLE, str(directory.relative_to(ROOT)),
                              meta["code_revision"])
        meta.update(status="complete", selected=selected)
    except (Exception, KeyboardInterrupt) as error:
        meta.update(status="failed", error=repr(error))
        raise
    finally:
        _write_json(manifest, meta)


def main() -> None:
    """Run the approved six-target subset once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    if TABLE.exists():
        raise FileExistsError(TABLE)
    directory = ROOT / "results/t10_pid_ma_validation"
    directory.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("fork")) as pool:
        for patient in TARGETS:
            tune(patient, directory / patient, pool)


if __name__ == "__main__":
    main()
