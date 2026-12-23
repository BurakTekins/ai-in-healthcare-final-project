"""Evaluate matched T11 and T09 checkpoints locally through T06."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.export_policy import export_policy
from src import training
from src.evaluation import (
    MINUTES_PER_DAY, evaluate, evaluation_seeds, evaluation_settings,
)
from src.metrics import aggregate_metrics
from src.t11 import EPOCHS, POINTS, REPEAT, TARGETS, digest, source_path


ROOT = training.ROOT
RESULTS = ROOT / "results"
PROTOCOL = evaluation_settings()
COUNT = PROTOCOL["rollouts"]
DAYS = PROTOCOL["days"]
STEPS = MINUTES_PER_DAY * DAYS // training.ENV["sample_minutes"]
KEY = ["patient", "repeat", "rollout_id", "seed", "sensor_seed"]
BG_ERROR = "ValueError: Glucose readings must be finite and nonnegative"


def epoch_plan(selected: int) -> list[int]:
    """Reuse identical evaluation points instead of counting a policy twice."""
    if type(selected) is not int or not 1 <= selected <= EPOCHS:
        raise ValueError("Invalid D006 selection")
    return sorted({*POINTS, selected})


def compare(data: pd.DataFrame, pid: pd.DataFrame) -> dict:
    """Pair both seeds and count strict wins against each patient's median."""
    def keys(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.duplicated(KEY[:3]).any():
            raise ValueError("Duplicate scenario")
        return frame[KEY].sort_values(KEY).reset_index(drop=True)

    if not keys(data).equals(keys(pid)):
        raise ValueError("Unmatched PID scenarios")
    medians = pid.groupby("patient").mean_risk.median()
    wins = data.mean_risk < data.patient.map(medians)
    return dict(**aggregate_metrics(data), pct_below_pid_median=100 * wins.mean())


def scores(directory: Path, model: Path, patient: str, method: str) -> pd.DataFrame:
    """Preserve T06 statuses and score only verified full D011 undershoots."""
    run = json.loads((directory / "run.json").read_text())
    seeds = evaluation_seeds(patient, REPEAT, COUNT)
    expected = dict(method=method, patient=patient, repeat=REPEAT,
                    test_seeds=seeds, sensor_seeds=[s + 1 for s in seeds],
                    days=DAYS, rollouts=COUNT, controller_factory=None,
                    announce_meals=False)
    if (any(run[k] != v for k, v in expected.items())
            or run["status"] not in ("complete", "failed")
            or digest(model) != run["checkpoint_input"]["sha256"]
            or digest(directory / run["frozen_checkpoint"]) != digest(model)):
        raise ValueError(f"Incompatible evaluation {directory}")
    failed = run["status"] == "failed"
    if failed != bool(run["errors"]):
        raise ValueError(f"Unexplained T06 status in {directory}")
    path = directory / ("partial_summary.csv" if failed else "summary.csv")
    data = pd.read_csv(path, float_precision="round_trip")
    rows = []
    for error in run["errors"]:
        i = error["rollout_id"]
        raw = directory / "rollouts" / f"rollout_{i:05d}.csv"
        sidecar = json.loads(raw.with_suffix(".failure.json").read_text())
        if (error["error"] != BG_ERROR or sidecar != dict(
                error, seed=seeds[i], sensor_seed=seeds[i] + 1)):
            raise ValueError(f"Unexpected failure {raw}")
        samples = pd.read_csv(raw, float_precision="round_trip")
        if not np.array_equal(samples.step, np.arange(STEPS)):
            raise ValueError(f"Incomplete trace {raw}")
        metrics = training.trajectory_metrics(samples.bg.tolist())
        if not metrics.pop("negative_steps"):
            raise ValueError(f"Unexpected T03 failure {raw}")
        rows.append(dict(rollout_id=i, **metrics))
    if rows:
        recovered = pd.DataFrame(rows)
        # A header-only CSV gives rollout IDs an object dtype.
        data = recovered if data.empty else pd.concat(
            [data, recovered], ignore_index=True
        )
    data = data.sort_values("rollout_id").reset_index(drop=True)
    if data.rollout_id.tolist() != list(range(COUNT)):
        raise ValueError(f"Missing or duplicate rollout in {directory}")
    return data.assign(patient=patient, repeat=REPEAT, seed=seeds,
                       sensor_seed=[s + 1 for s in seeds], t06_status=run["status"])


def measure(
    model: Path, method: str, patient: str, epoch: int, selected: bool,
    workers: int,
) -> pd.DataFrame:
    """Keep selected RL-Trans runs under the standard T06 output root."""
    payload = torch.load(model, weights_only=True, map_location="cpu")
    meta = payload["metadata"]
    if (payload["epoch"] != epoch or meta["patient"] != patient
            or meta["method"] != method or meta["repeat"] != REPEAT):
        raise ValueError(f"Wrong policy {model}")
    if method == "rl_trans" and (
        meta["source_sha256"] != digest(source_path(patient))
        or meta["schedule"]["epochs"] != EPOCHS
    ):
        raise ValueError("Wrong transfer source or budget")
    root = RESULTS if selected else RESULTS / "t11_points" / str(epoch)
    directory = root / method / patient / f"seed{REPEAT}"
    if not directory.exists():
        try:
            evaluate(method, patient, REPEAT, checkpoint=model,
                     workers=workers, output_root=root)
        except RuntimeError:
            if not (directory / "partial_summary.csv").exists():
                raise
    data = scores(directory, model, patient, method)
    return data.assign(method=method, epoch=epoch, selected=selected)


def main() -> None:
    """Read frozen selections and produce matched Figure 6 data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t09", required=True, type=Path)
    parser.add_argument("--store", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args()
    base = args.t09 / "results/rl_scratch"
    pid = pd.read_csv(base / "t09_pid_rollouts.csv", float_precision="round_trip")
    scratch = pd.read_csv(base / "t09_rollouts.csv", float_precision="round_trip")
    reference = scratch[(scratch.role == "target") &
                        scratch.rules.str.split("|", regex=False).map(
                            lambda rules: "released" in rules)]
    compare(reference, pid)
    plan = json.loads((base / "checkpoint_plan.json").read_text())
    frames = []
    for patient in TARGETS:
        models = args.store / "checkpoints/t11" / patient
        report = args.store / "results/t11" / patient
        selection = json.loads((report / "selection.json").read_text())
        chosen = selection["released"]
        if selection["final"] != EPOCHS:
            raise ValueError(f"Incomplete transfer run for {patient}")
        for epoch in epoch_plan(chosen):
            model = models / f"epoch_{epoch}.pt"
            frames.append(measure(model, "rl_trans", patient, epoch,
                                  epoch == chosen, args.workers))
        job, = [j for j in plan if j["patient"] == patient and "released" in j["rules"]]
        for epoch in POINTS:
            if epoch == 0:
                continue
            source = args.t09 / "checkpoints/t08" / job["run_id"] / f"itr_{epoch-1}.pt"
            policy = ROOT / "checkpoints/t11_reference" / patient / f"epoch_{epoch}.pt"
            policy.parent.mkdir(parents=True, exist_ok=True)
            if not policy.exists():
                export_policy(source, policy)
            frames.append(measure(policy, "rl_scratch", patient, epoch,
                                  False, args.workers))
    data = pd.concat(frames, ignore_index=True)
    rows = []
    for method, points in (("rl_trans", POINTS), ("rl_scratch", POINTS[1:])):
        arm = data[data.method == method]
        for epoch in points:
            rows.append(dict(method=method, epoch=epoch,
                             **compare(arm[arm.epoch == epoch], pid)))
        selected = arm[arm.selected] if method == "rl_trans" else reference
        rows.append(dict(method=method, epoch="selected", **compare(selected, pid)))
    for name, frame in (("rl_trans_by_epoch", pd.DataFrame(rows)),
                        ("t11_matched_rollouts", data)):
        path = RESULTS / f"{name}.csv"
        text = frame.to_csv(index=False)
        if not path.exists():
            path.write_text(text)
        elif path.read_text() != text:
            raise ValueError(f"Conflicting report {path}")


if __name__ == "__main__":
    main()
