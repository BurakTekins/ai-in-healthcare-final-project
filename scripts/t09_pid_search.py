"""Run D015 for the six T09 targets with full-horizon D011 scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from scripts.t09_evaluate import REPEAT, RESULTS, ROOT, TARGETS
from scripts.tune_pid import append_selected_gains
from src.controllers.pid import CONFIG_PATH, PIDController
from src.env import BGEnv
from src.meals import meal_scenario
from src.metrics import ROLLOUT_COLUMNS
from src.pid_tuning import (
    AXES, MINUTES_PER_DAY, Gains, _record_csv, _write_json, compare_with_paper,
    load_search_settings, provenance, refine_grid, validation_seeds,
)
from src.training import cache_simulator_parameters, trajectory_metrics


SETTINGS = load_search_settings()
COUNT = SETTINGS["validation_rollouts"]
DAYS = SETTINGS["days"]
SETPOINT = yaml.safe_load(CONFIG_PATH.read_text())["target_glucose"]
TABLE = RESULTS / "pid_gains.csv"


def score_readings(readings: list[float]) -> dict:
    """Keep the CSV schema stable across both D011 metric paths."""
    metrics = trajectory_metrics(readings)
    return {key: metrics[key] for key in ("negative_steps", *ROLLOUT_COLUMNS)}


def simulate(job: tuple[str, Gains, int]) -> dict:
    """Run a fresh validation environment and keep all terminal steps."""
    patient, gains, seed = job
    if patient not in TARGETS or seed not in validation_seeds(patient, REPEAT, COUNT):
        raise ValueError("Expected a paired T09 validation base seed")
    start = perf_counter()
    env = BGEnv(patient, seed, meal_scenario(patient, seed), announce_meals=False)
    env.set_reward_mode("evaluation")
    obs, info = env.reset()
    if info["seeds"] != dict(numpy=seed, scenario=seed, sensor=seed + 1):
        raise ValueError("Simulator seed mismatch")
    cache_simulator_parameters(env.upstream)
    controller = PIDController(*gains)
    controller.reset(info["patient_params"])
    steps = DAYS * MINUTES_PER_DAY // env.settings["sample_minutes"]
    readings = []
    for _ in range(steps):
        obs, _, _, _, info = env.step(controller.act(obs, info))
        readings.append(info["bg"])
    return dict(seed=seed, sensor_seed=seed + 1, steps=steps,
                **score_readings(readings), seconds=perf_counter() - start)


def best_candidate(scores: list[tuple[Gains, list[float]]]) -> tuple[Gains, float]:
    """Apply the T05 running minimum in original grid order."""
    ranked = []
    for gains, values in scores:
        if (len(values) != COUNT or not np.isfinite(values).all()
                or min(values) < 0):
            raise ValueError("Incomplete or invalid candidate risk")
        ranked.append((gains, float(np.median(values))))
    return min(ranked, key=lambda item: item[1])


def tune(patient: str, directory: Path, pool: ProcessPoolExecutor) -> None:
    """Persist each validation result, then publish the selected gain set."""
    directory.mkdir(parents=True, exist_ok=False)
    seeds = validation_seeds(patient, REPEAT, COUNT)
    meta = provenance()
    for name in ("scripts/t09_pid_search.py", "scripts/t09_evaluate.py",
                 "src/training.py", "config/patients.yaml"):
        meta["file_sha256"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    meta.update(status="running", method="pid", patient=patient, repeat=REPEAT,
                validation_seeds=seeds, settings=SETTINGS, setpoint=SETPOINT)
    manifest = directory / "run.json"
    _write_json(manifest, meta)
    grid = SETTINGS["initial_grid"]
    scores = []
    try:
        for index in range(SETTINGS["rounds"]):
            candidates = list(product(*(grid[key] for key in AXES)))
            jobs = [(patient, gains, s) for gains in candidates for s in seeds]
            results = pool.map(simulate, jobs)
            for gains in candidates:
                key = dict(round=index, **dict(zip(AXES, gains, strict=True)))
                risks = []
                for i, seed in enumerate(seeds):
                    row = next(results)
                    if row["seed"] != seed:
                        raise ValueError("Mismatched validation order")
                    _record_csv(directory / "rollouts.csv",
                                dict(**key, rollout_id=i, **row))
                    risks.append(row["mean_risk"])
                scores.append((gains, risks))
                _record_csv(directory / "candidates.csv", dict(
                    **key, validation_median_risk=float(np.median(risks))))
            best, risk = best_candidate(scores)
            print(patient, index, len(scores), risk, flush=True)
            if index + 1 < SETTINGS["rounds"]:
                grid = refine_grid(best, index, SETTINGS)
        selected = dict(
            method="pid", patient=patient, repeat=REPEAT, setpoint=SETPOINT,
            **dict(zip(AXES, best, strict=True)), validation_median_risk=risk,
            validation_rollouts=COUNT, validation_seeds=seeds, days=DAYS,
            search_rounds=SETTINGS["rounds"],
        )
        for row in compare_with_paper("pid", patient, best):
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
    """Run a fresh six-patient search only on explicit request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args()
    if TABLE.exists():
        raise FileExistsError(TABLE)
    directory = RESULTS / "t09_pid_validation"
    directory.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("fork")) as pool:
        for patient in TARGETS:
            tune(patient, directory / patient, pool)


if __name__ == "__main__":
    main()
