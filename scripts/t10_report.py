"""Reconcile T06 meal-announcement results and compare the six T10 targets."""

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
from scipy.stats import median_test
import torch

from scripts.t09_report import (
    COUNT, DAYS, NEGATIVE_ERROR, STEPS, check_pairs, read_trajectory, summarize,
)
from scripts.t10_pid_ma import REPEAT, TABLE, TARGETS
from scripts.t10_queue import ROOT, SETTINGS
from src.evaluation import SUMMARY_COLUMNS, evaluation_seeds, load_pid_gains


RESULTS = ROOT / "results"
OUT = RESULTS / "rl_ma"
METHODS = ("rl_ma", "bb", "pid_ma")


def validate_protocol(record: dict, patient: str, method: str) -> None:
    """Validate D009 test allocation, announcement mode and controller."""
    seeds = evaluation_seeds(patient, REPEAT, COUNT)
    expected = dict(method=method, patient=patient, repeat=REPEAT,
                    days=DAYS, rollouts=COUNT, announce_meals=True,
                    test_seeds=seeds, sensor_seeds=[s + 1 for s in seeds],
                    controller_factory="src.t10._controller" if method == "rl_ma" else None)
    if (method not in METHODS or patient not in TARGETS
            or record["status"] not in {"complete", "failed"}
            or any(record[k] != v for k, v in expected.items())):
        raise ValueError(f"Unexpected T06 protocol for {patient} {method}")
    if method == "pid_ma":
        gains = load_pid_gains(TABLE, method, patient, REPEAT)
        if (tuple(record["pid_gains"]) != gains
                or record["gains_input"]["sha256"] != hashlib.sha256(TABLE.read_bytes()).hexdigest()):
            raise ValueError(f"Wrong PID-MA input for {patient}")


def selected_policies() -> dict[str, dict]:
    """Reconcile the successful run log with D006 exports and epoch files."""
    policies = {}
    with (RESULTS / "t10/training_runs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "completed":
                continue
            patient = row["patient"]
            run = row["run_id"]
            if (patient in policies or int(row["repeat"]) != REPEAT
                    or int(row["epochs"]) != SETTINGS["epochs"]):
                raise ValueError(f"Conflicting training entry {run}")
            output = RESULTS / "t10" / run
            models = ROOT / "checkpoints/t10" / run
            meta = json.loads((output / "metadata.json").read_text())
            choice = json.loads((output / "selection.json").read_text())
            epoch = choice["released"]
            path = models / "selected.pt"
            saved = torch.load(path, weights_only=True, map_location="cpu")
            state = torch.load(models / f"itr_{epoch-1}.pt",
                               weights_only=True, map_location="cpu")
            if (meta["patient"] != patient or meta["method"] != "rl_ma"
                    or saved["metadata"] != meta or state["metadata"] != meta
                    or epoch != saved["epoch"] or state["row"]["epoch"] != epoch
                    or choice["final"] != SETTINGS["epochs"] or meta["repeat"] != REPEAT):
                raise ValueError(f"Wrong policy for {patient}")
            torch.testing.assert_close(saved["policy"], state["networks"]["policy"],
                                       rtol=0, atol=0)
            policies[patient] = dict(run_id=run, epoch=epoch,
                                     sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if set(policies) != set(TARGETS):
        raise ValueError("Incomplete T10 training cohort")
    return policies


def audit(patient: str, method: str, policy: dict | None = None) -> pd.DataFrame:
    """Check all raw horizons and retain only explained T03 undershoot errors."""
    folder = RESULTS / method / patient / f"seed{REPEAT}"
    run = json.loads((folder / "run.json").read_text())
    validate_protocol(run, patient, method)
    if method == "rl_ma":
        policy_file = folder / "policy.json"
        if not policy or ((policy_file.exists() or run["status"] == "complete")
                          and json.loads(policy_file.read_text()) != policy):
            raise ValueError(f"Unmatched policy for {patient}")
    if len(list((folder / "rollouts").glob("rollout_*.csv"))) != COUNT:
        raise ValueError(f"Incomplete rollouts in {folder}")
    rows = []
    for i, seed in enumerate(run["test_seeds"]):
        raw = folder / "rollouts" / f"rollout_{i:05d}.csv"
        metrics = read_trajectory(raw, STEPS, i, seed)
        rows.append(dict(method=method, patient=patient, repeat=REPEAT,
                         rollout_id=i, seed=seed, sensor_seed=seed + 1,
                         t06_status=run["status"], **metrics))
    frame = pd.DataFrame(rows)
    negative = frame.negative_steps > 0
    errors = [dict(rollout_id=i, error=NEGATIVE_ERROR)
              for i in frame.loc[negative, "rollout_id"]]
    if (sorted(run["errors"], key=lambda e: e["rollout_id"]) != errors
            or bool(errors) != (run["status"] == "failed")):
        raise ValueError(f"Unexplained T06 error in {folder}")
    name = "partial_summary.csv" if errors else "summary.csv"
    original = pd.read_csv(folder / name, float_precision="round_trip")
    scored = frame.loc[~negative].reset_index(drop=True)
    pd.testing.assert_frame_equal(scored[list(SUMMARY_COLUMNS)], original,
                                  check_dtype=False, atol=1e-12, rtol=1e-12)
    keys = ["rollout_id", "seed", "sensor_seed"]
    timing = pd.read_csv(folder / "timings.csv")
    pd.testing.assert_frame_equal(scored[keys].assign(steps=STEPS),
                                  timing[keys + ["steps"]], check_dtype=False)
    return frame


def compare(rl: pd.DataFrame, bb: pd.DataFrame, pid: pd.DataFrame) -> list[dict]:
    """Check matched scenarios before computing the project section 8 criteria."""
    rows = []
    for name, reference in (("bb", bb), ("pid_ma", pid)):
        check_pairs(rl, reference)
        difference = rl.mean_risk.median() - reference.mean_risk.median()
        hypo = rl.pct_hypo.mean() - reference.pct_hypo.mean()
        result = median_test(rl.mean_risk, reference.mean_risk)
        rows.append(dict(reference=name, median_risk_difference=difference,
                         mean_hypo_difference_pp=hypo, mood_p=result.pvalue,
                         lower_risk_significant=difference < 0 and result.pvalue < 0.05))
    return rows


def main() -> None:
    """Write separate T10 audit tables without overwriting original results."""
    policies = selected_policies()
    patients = []
    groups = {}
    cohort = []
    for method in METHODS:
        frames = []
        for patient in TARGETS:
            policy = policies[patient] if method == "rl_ma" else None
            data = audit(patient, method, policy)
            frames.append(data)
            patients.append(dict(method=method, patient=patient, **summarize(data)))
        groups[method] = pd.concat(frames, ignore_index=True)
        cohort.append(dict(method=method, **summarize(groups[method])))
    comparison = compare(*(groups[k] for k in METHODS))
    reports = {
        "selected_policies": pd.DataFrame(
            [dict(patient=p, **v) for p, v in policies.items()]),
        "matched_rollouts": pd.concat(groups.values(), ignore_index=True),
        "patients": pd.DataFrame(patients),
        "cohort": pd.DataFrame(cohort),
        "comparisons": pd.DataFrame(comparison),
    }
    for name, frame in reports.items():
        path = OUT / f"{name}.csv"
        content = frame.to_csv(index=False)
        if path.exists():
            if path.read_text() != content:
                raise ValueError(f"Conflicting report {path}")
        else:
            with path.open("x") as stream:
                stream.write(content)


if __name__ == "__main__":
    main()
