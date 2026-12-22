"""Audit T06 outputs and summarize T09 without changing T06 run status."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.t09_evaluate import OUT, REPEAT, ROOT, SOURCES, TARGETS
from src.evaluation import (
    MINUTES_PER_DAY, SUMMARY_COLUMNS, evaluation_seeds, evaluation_settings,
)
from src.metrics import aggregate_metrics
from src.training import trajectory_metrics


SETTINGS = evaluation_settings()
COUNT = SETTINGS["rollouts"]
DAYS = SETTINGS["days"]
MINUTES = yaml.safe_load((ROOT / "config/env.yaml").read_text())["sample_minutes"]
STEPS = DAYS * MINUTES_PER_DAY // MINUTES
NEGATIVE_ERROR = "ValueError: Glucose readings must be finite and nonnegative"
KEY = ["patient", "repeat", "rollout_id", "seed", "sensor_seed"]


def verify_manifest(run: dict, patient: str, method: str) -> None:
    """Check D009 pairs and protocol before reading any outcome."""
    seeds = evaluation_seeds(patient, REPEAT, COUNT)
    expected = dict(patient=patient, method=method, repeat=REPEAT, days=DAYS,
                    rollouts=COUNT, test_seeds=seeds, announce_meals=False,
                    controller_factory=None, sensor_seeds=[s + 1 for s in seeds])
    if (run["status"] not in {"complete", "failed"}
            or any(run[k] != v for k, v in expected.items())):
        raise ValueError(f"Invalid T06 protocol for {patient}")
    if method == "pid" and not (run["pid_gains"] and run["gains_input"]):
        raise ValueError(f"Missing frozen gains for {patient}")


def check_pairs(reference: pd.DataFrame, comparison: pd.DataFrame) -> None:
    """Require exactly one case per patient, repeat and scenario in both arms."""
    def keys(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.duplicated(KEY[:3]).any():
            raise ValueError("Duplicate rollout")
        return frame[KEY].sort_values(KEY).reset_index(drop=True)

    if not keys(reference).equals(keys(comparison)):
        raise ValueError("Unmatched test scenarios")


def read_trajectory(path: Path, steps: int, index: int, seed: int) -> dict:
    """Score complete trajectories only, retaining raw D012 failures."""
    raw = pd.read_csv(path, usecols=["step", "bg"], float_precision="round_trip")
    if not np.array_equal(raw.step, np.arange(steps)):
        raise ValueError(f"Invalid horizon in {path}")
    metrics = trajectory_metrics(raw.bg.tolist())
    sidecar = path.with_suffix(".failure.json")
    if metrics["negative_steps"]:
        expected = dict(rollout_id=index, seed=seed, sensor_seed=seed + 1,
                        error=NEGATIVE_ERROR)
        if not sidecar.exists() or json.loads(sidecar.read_text()) != expected:
            raise ValueError(f"Missing or unexpected error in {path}")
    elif sidecar.exists():
        raise ValueError(f"Unresolved error in {path}")
    return metrics


def audit(job: dict, method: str = "rl_scratch") -> pd.DataFrame:
    """Reconcile raw metrics with both successful and partial T06 records."""
    patient = job["patient"]
    directory = ROOT / job["output_root"] / method / patient / f"seed{REPEAT}"
    run = json.loads((directory / "run.json").read_text())
    verify_manifest(run, patient, method)
    if method == "rl_scratch":
        frozen = directory / run["frozen_checkpoint"]
        digest = hashlib.sha256(frozen.read_bytes()).hexdigest()
        if digest != job["sha256"] or digest != run["checkpoint_input"]["sha256"]:
            raise ValueError(f"Checkpoint mismatch in {directory}")
    paths = sorted((directory / "rollouts").glob("rollout_*.csv"))
    if len(paths) != COUNT:
        raise ValueError(f"Missing or extra trajectories in {directory}")
    rows = []
    for i, seed in enumerate(run["test_seeds"]):
        path = directory / "rollouts" / f"rollout_{i:05d}.csv"
        rows.append(dict(
            method=method, patient=patient, role=job["role"], repeat=REPEAT,
            epoch=job.get("epoch"), rules="|".join(job["rules"]), rollout_id=i,
            seed=seed, sensor_seed=seed + 1, t06_status=run["status"],
            raw=str(path.relative_to(ROOT)), **read_trajectory(path, STEPS, i, seed),
        ))
    data = pd.DataFrame(rows)
    negative = data.negative_steps > 0
    errors = [dict(rollout_id=i, error=NEGATIVE_ERROR)
              for i in data.loc[negative, "rollout_id"]]
    if (sorted(run["errors"], key=lambda e: e["rollout_id"]) != errors
            or bool(errors) != (run["status"] == "failed")):
        raise ValueError(f"Unexpected T06 status in {directory}")
    name = "partial_summary.csv" if errors else "summary.csv"
    original = pd.read_csv(directory / name, float_precision="round_trip")
    scored = data.loc[~negative].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        scored[list(SUMMARY_COLUMNS)], original, check_dtype=False,
        rtol=1e-12, atol=1e-12,
    )
    timings = pd.read_csv(directory / "timings.csv")
    keys = ["rollout_id", "seed", "sensor_seed"]
    pd.testing.assert_frame_equal(
        scored[keys].assign(steps=STEPS), timings[keys + ["steps"]],
        check_dtype=False,
    )
    return data


def summarize(data: pd.DataFrame) -> dict:
    """Include absolute failures and simulator undershoots alongside T03."""
    return dict(failures=int(data.failure.sum()),
                negative_rollouts=int((data.negative_steps > 0).sum()),
                negative_steps=int(data.negative_steps.sum()),
                **aggregate_metrics(data))


def publish(name: str, data: pd.DataFrame) -> None:
    """Allow a verified rerun but never overwrite changed results."""
    path = OUT / name
    content = data.to_csv(index=False)
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Conflicting report {path}")
    else:
        with path.open("x") as stream:
            stream.write(content)


def main() -> None:
    """Produce matched Figure 5b data, optionally adding T05 comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-pid", action="store_true")
    args = parser.parse_args()
    plan = json.loads((OUT / "checkpoint_plan.json").read_text())
    groups = {}
    patients = []
    frames = []
    for job in plan:
        data = audit(job)
        frames.append(data)
        for rule in job["rules"]:
            groups.setdefault(rule, []).append(data)
            patients.append(dict(patient=job["patient"], role=job["role"],
                                 epoch=job["epoch"], rule=rule,
                                 t06_status=data.t06_status.iloc[0],
                                 **summarize(data)))
    selected = pd.concat(groups["released"])
    if (set(selected.patient) != set(SOURCES + TARGETS)
            or len(selected) != COUNT * len(SOURCES + TARGETS)):
        raise ValueError("Incomplete released cohort")
    reference = selected[selected.patient.isin(TARGETS)]
    results = []
    for rule in ("released", "strict", "minimum_risk", "final"):
        data = pd.concat(groups[rule])
        targets = data[data.role == "target"]
        check_pairs(reference, targets)
        results.append(dict(rule=rule, **summarize(targets)))
    publish("t09_rollouts.csv", pd.concat(frames))
    publish("t09_patients.csv", pd.DataFrame(patients))
    publish("figure5b.csv", pd.DataFrame(results))
    if args.with_pid:
        pid = pd.concat([audit(dict(patient=p, rules=["pid"], role="target",
                                    output_root="results"), "pid") for p in TARGETS])
        check_pairs(reference, pid)
        publish("t09_pid_rollouts.csv", pid)
        publish("t09_vs_pid.csv", pd.DataFrame([
            results[0], dict(rule="pid", **summarize(pid)),
        ]))


if __name__ == "__main__":
    main()
