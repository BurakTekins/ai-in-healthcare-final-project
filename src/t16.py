"""Paired evaluation of frozen T09 policies under the D013 intervention."""

import copy
import csv
import hashlib
import json
import math
import multiprocessing
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from bgp.simglucose.simulation.scenario import Action, Scenario
from src.env import BGEnv, CONFIG_PATH as ENV_CONFIG_PATH
from src.evaluation import (
    RAW_COLUMNS, ROOT, _provenance, evaluation_seeds, evaluation_settings,
    load_checkpoint,
)
from src.meals import meal_scenario


CONFIG_PATH = ROOT / "config/t16.yaml"
METRICS = ("mean_bg", "pct_eu", "pct_hyper", "mean_risk")
NEGATIVE_ERROR = "ValueError: Glucose readings must be finite and nonnegative"


def settings() -> dict[str, Any]:
    """Read the fixed intervention and predetermined example selection."""
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


class ScaledMealScenario(Scenario):
    """Scale a copied scenario's grams once, preserving its random stream."""

    def __init__(self, source: Scenario, multiplier: float) -> None:
        if isinstance(source, ScaledMealScenario):
            raise ValueError("Meal scenario is already scaled")
        if (isinstance(multiplier, bool) or not math.isfinite(multiplier)
                or multiplier <= 0):
            raise ValueError("Multiplier must be finite and positive")
        super().__init__(start_time=source.start_time)
        self.source = copy.deepcopy(source)
        self.multiplier = float(multiplier)

    @property
    def seed(self) -> int:
        """Expose the underlying seed for BGEnv's scenario-copy boundary."""
        return self.source.seed

    @seed.setter
    def seed(self, value: int) -> None:
        self.source.seed = value

    def reset(self) -> None:
        """Replay the original unscaled random stream."""
        self.source.reset()

    def get_action(self, time: datetime) -> Action:
        """Multiply consumed grams without mutating the daily plan."""
        return Action(meal=self.source.get_action(time).meal * self.multiplier)


def load_plan(store: Path = ROOT, verify: bool = True) -> list[dict[str, Any]]:
    """Resolve exactly the six committed released T09 target selections."""
    groups = yaml.safe_load(
        (ROOT / "config/patients.yaml").read_text(),
    )["groups"]
    targets = [p for group in groups.values() for p in group["targets"]]
    records = json.loads((ROOT / settings()["checkpoint_plan"]).read_text())
    plan = []
    for patient in targets:
        matches = [row for row in records if row["patient"] == patient
                   and row["role"] == "target" and "released" in row["rules"]]
        if len(matches) != 1:
            raise ValueError(f"Require one released checkpoint for {patient}")
        row = dict(matches[0])
        row["checkpoint"] = store / row["checkpoint"]
        evaluation_seeds(patient, row["repeat"], 1)
        if verify:
            path = row["checkpoint"]
            if not path.is_file():
                raise FileNotFoundError(f"Missing T09 checkpoint: {path}")
            if _digest(path) != row["sha256"]:
                raise ValueError(f"T09 checkpoint checksum mismatch: {path}")
            payload = torch.load(path, weights_only=True, map_location="cpu")
            meta = payload["metadata"]
            if (payload["epoch"] != row["epoch"] or meta["patient"] != patient
                    or meta["repeat"] != row["repeat"]
                    or meta["method"] != "rl_scratch"):
                raise ValueError(f"T09 checkpoint metadata mismatch: {path}")
            load_checkpoint(path)
        plan.append(row)
    return plan


def _validate_trace(frame: pd.DataFrame, steps: int) -> None:
    if not set(RAW_COLUMNS).issubset(frame.columns):
        raise ValueError("Missing raw trajectory columns")
    if not np.array_equal(frame.step, np.arange(steps)):
        raise ValueError("Invalid trajectory horizon or step sequence")
    numeric = frame[[name for name in RAW_COLUMNS if name != "time"]]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite trajectory values")
    clock = pd.to_datetime(frame.time, errors="raise")
    minutes = yaml.safe_load(ENV_CONFIG_PATH.read_text())["sample_minutes"]
    if not (clock.diff().iloc[1:] == pd.Timedelta(minutes=minutes)).all():
        raise ValueError("Invalid trajectory time sequence")
    if (frame.carbs < 0).any() or (frame.insulin < 0).any():
        raise ValueError("Negative carbohydrates or delivered insulin")


def paired_metrics(
    baseline: pd.DataFrame, increased: pd.DataFrame, steps: int,
) -> dict[str, Any]:
    """Audit matched consumed meals and score true glucose without clipping."""
    from src.training import trajectory_metrics

    for frame in (baseline, increased):
        _validate_trace(frame, steps)
    baseline_time = pd.to_datetime(baseline.time)
    if not baseline_time.equals(pd.to_datetime(increased.time)):
        raise ValueError("Unmatched trajectory times")
    factor = settings()["carbohydrate_multiplier"]
    if not np.allclose(increased.carbs, baseline.carbs * factor,
                       rtol=1e-12, atol=1e-12):
        raise ValueError("Meal amounts or times violate D013 pairing")
    if not np.array_equal(increased.carbs > 0, baseline.carbs > 0):
        raise ValueError("Meal count violates D013 pairing")
    result = {}
    for condition, frame in (("baseline", baseline), ("increased", increased)):
        metrics = dict(mean_bg=float(frame.bg.mean()),
                       **trajectory_metrics(frame.bg.tolist()))
        result.update({f"{key}_{condition}": value
                       for key, value in metrics.items()})
    for key in METRICS:
        result[f"{key}_difference"] = (
            result[f"{key}_increased"] - result[f"{key}_baseline"]
        )
    result["meal_steps"] = int((baseline.carbs > 0).sum())
    result["carbs_baseline"] = float(baseline.carbs.sum())
    result["carbs_increased"] = float(increased.carbs.sum())
    return result


def _reusable_baseline(job: dict[str, Any], steps: int) -> Path | None:
    if job.get("baseline_root") is None:
        return None
    directory = (job["baseline_root"] / "rl_scratch" / job["patient"]
                 / f"seed{job['repeat']}")
    index = job["rollout_id"]
    path = directory / "rollouts" / f"rollout_{index:05d}.csv"
    if not path.exists():
        return None
    run = json.loads((directory / "run.json").read_text())
    expected = evaluation_seeds(job["patient"], job["repeat"], run["rollouts"])
    if (run["status"] not in {"complete", "failed"}
            or run["method"] != "rl_scratch"
            or run["patient"] != job["patient"]
            or run["repeat"] != job["repeat"] or run["days"] != job["days"]
            or run["announce_meals"] or run["controller_factory"] is not None
            or run["test_seeds"] != expected
            or run["sensor_seeds"] != [seed + 1 for seed in expected]
            or index >= len(expected)
            or run["checkpoint_input"]["sha256"] != job["sha256"]):
        raise ValueError(f"Unmatched T09 baseline protocol: {directory}")
    for name in ("config/env.yaml", "config/meals.yaml", "config/metrics.yaml",
                 "config/seeds.yaml", "config/agent.yaml", "src/env.py",
                 "src/meals.py", "src/agents/sac_gru.py"):
        if run["file_sha256"][name] != _digest(ROOT / name):
            raise ValueError(f"Changed T09 baseline input: {name}")
    frame = pd.read_csv(path, float_precision="round_trip")
    _validate_trace(frame, steps)
    sidecar = path.with_suffix(".failure.json")
    error = dict(rollout_id=index, seed=expected[index],
                 sensor_seed=expected[index] + 1, error=NEGATIVE_ERROR)
    errors = run.get("errors", [])
    if (frame.bg < 0).any():
        expected_error = {"rollout_id": index, "error": NEGATIVE_ERROR}
        if (not sidecar.is_file() or json.loads(sidecar.read_text()) != error
                or expected_error not in errors):
            raise ValueError(f"Unresolved negative T09 baseline: {path}")
    elif sidecar.exists() or any(row["rollout_id"] == index for row in errors):
        raise ValueError(f"Unresolved T09 baseline error: {path}")
    return path


def _simulate(env: BGEnv, controller: Any, steps: int, path: Path,
              obs: np.ndarray, info: dict[str, Any]) -> None:
    controller.reset(info["patient_params"])
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RAW_COLUMNS)
        writer.writeheader()
        with torch.inference_mode():
            for step in range(steps):
                obs, reward, _, _, info = env.step(controller.act(obs, info))
                writer.writerow(dict(
                    step=step, time=info["time"].isoformat(), bg=info["bg"],
                    cgm=info["cgm"], carbs=info["carbs"],
                    insulin=info["insulin"], reward=reward,
                ))


def run_pair(job: dict[str, Any]) -> dict[str, Any]:
    """Retain both full T06 traces, then audit and summarize one pair."""
    checkpoint = job["checkpoint"]
    if _digest(checkpoint) != job["sha256"]:
        raise ValueError("Frozen checkpoint checksum mismatch")
    index = job["rollout_id"]
    base = evaluation_seeds(job["patient"], job["repeat"], index + 1)[-1]
    minutes = yaml.safe_load(ENV_CONFIG_PATH.read_text())["sample_minutes"]
    steps = job["days"] * 1440 // minutes
    directory = (job["directory"] / "rollouts" / job["patient"]
                 / f"seed{job['repeat']}" / f"rollout_{index:05d}")
    directory.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(job["torch_threads"])
    try:
        controller = load_checkpoint(checkpoint)
        original = meal_scenario(job["patient"], base)
        initial = None
        reused = _reusable_baseline(job, steps)
        conditions = (("baseline", 1.0),
                      ("increased", settings()["carbohydrate_multiplier"]))
        for condition, factor in conditions:
            env = BGEnv(job["patient"], base,
                        ScaledMealScenario(original, factor))
            env.set_reward_mode("evaluation")
            obs, info = env.reset()
            if info["seeds"] != {"numpy": base, "scenario": base,
                                 "sensor": base + 1}:
                raise ValueError("Effective simulator seeds violate D009")
            state = (info["time"], info["bg"], info["cgm"],
                     info["patient_params"])
            if initial is None:
                initial = (obs.copy(), info["raw_obs"].copy(), state)
            elif (state != initial[2] or not np.array_equal(obs, initial[0])
                  or not np.array_equal(info["raw_obs"], initial[1])):
                raise ValueError("Unmatched initial conditions")
            target = directory / f"{condition}.csv"
            if condition == "baseline" and reused is not None:
                with reused.open("rb") as source, target.open("xb") as dest:
                    shutil.copyfileobj(source, dest)
            else:
                _simulate(env, controller, steps, target, obs, info)
        baseline = pd.read_csv(
            directory / "baseline.csv", float_precision="round_trip",
        )
        increased = pd.read_csv(
            directory / "increased.csv", float_precision="round_trip",
        )
        result = dict(patient=job["patient"], repeat=job["repeat"],
                      rollout_id=index, seed=base, sensor_seed=base + 1,
                      checkpoint_sha256=job["sha256"],
                      baseline_reused=reused is not None,
                      **paired_metrics(baseline, increased, steps))
        _json(directory / "pair.json", dict(
            **result, seconds=time.perf_counter() - start,
            baseline_source=str(reused) if reused is not None else None,
            raw_sha256={name: _digest(directory / f"{name}.csv")
                        for name in ("baseline", "increased")},
        ))
        return result
    except (Exception, KeyboardInterrupt) as error:
        _json(directory / "failure.json", dict(
            seed=base, sensor_seed=base + 1, rollout_id=index,
            error=f"{type(error).__name__}: {error}",
        ))
        raise
    finally:
        torch.set_num_threads(previous_threads)


def summarize_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Report mean glucose/percentages and D011 median risk per patient."""
    if pairs.empty:
        raise ValueError("No paired rollouts")
    if pairs.duplicated(["patient", "repeat", "rollout_id"]).any():
        raise ValueError("Duplicate paired rollout")
    rows = []
    for patient, group in pairs.groupby("patient", sort=True):
        for metric in METRICS:
            values = {}
            for condition in ("baseline", "increased"):
                column = group[f"{metric}_{condition}"]
                values[condition] = float(
                    column.median() if metric == "mean_risk" else column.mean()
                )
            unit = ("percentage points" if metric.startswith("pct_")
                    else "mg/dL" if metric == "mean_bg" else "risk")
            rows.append(dict(
                patient=patient, metric=metric, rollouts=len(group),
                aggregation="median" if metric == "mean_risk" else "mean",
                **values, difference=values["increased"] - values["baseline"],
                difference_unit=unit,
            ))
    return pd.DataFrame(rows)


def write_report(directory: Path) -> None:
    """Build the table and predetermined example figures from saved pairs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = json.loads((directory / "run.json").read_text())
    if run["status"] != "complete":
        raise ValueError("Cannot report an incomplete T16 experiment")
    pairs = pd.read_csv(directory / "paired_rollouts.csv")
    expected = {(row["patient"], row["repeat"], i)
                for row in run["plan"] for i in range(run["rollouts"])}
    keys = set(pairs[["patient", "repeat", "rollout_id"]].itertuples(
        index=False, name=None,
    ))
    if keys != expected or len(pairs) != len(expected):
        raise ValueError("Incomplete or duplicate T16 cohort")
    for record in pairs.to_dict("records"):
        raw = (directory / "rollouts" / record["patient"]
               / f"seed{record['repeat']}"
               / f"rollout_{record['rollout_id']:05d}")
        audit = json.loads((raw / "pair.json").read_text())
        for condition in ("baseline", "increased"):
            digest = _digest(raw / f"{condition}.csv")
            if digest != audit["raw_sha256"][condition]:
                raise ValueError(f"Raw trajectory checksum mismatch: {raw}")
        for key, value in record.items():
            saved = audit[key]
            if isinstance(saved, (int, float)) and not isinstance(saved, bool):
                matches = np.isclose(value, saved, rtol=1e-12, atol=1e-12)
            else:
                matches = value == saved
            if not matches:
                raise ValueError(f"Paired summary disagrees with audit: {key}")
    table = summarize_pairs(pairs)
    outputs = [directory / name for name in (
        "comparison.csv", "comparison.md", "time_in_range.png",
        "glucose_example.png",
    )]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Preserve existing T16 report")
    table.to_csv(outputs[0], index=False, mode="x")
    lines = ["# T16: evaluation-only carbohydrate increase", "",
             "Extension results are separate from the replication. "
             "Differences are increased minus baseline.",
             "Risk is the median of rollout mean risks; "
             "glucose and time percentages are means.",
             "Time differences are percentage points. Per-rollout paired "
             "differences remain in paired_rollouts.csv.",
             "", "| Patient | Metric | Baseline | Increased | Difference | "
             "Unit |",
             "| --- | --- | ---: | ---: | ---: | --- |"]
    for row in table.itertuples():
        lines.append(f"| {row.patient} | {row.metric} | {row.baseline:.6g} | "
                     f"{row.increased:.6g} | {row.difference:.6g} | "
                     f"{row.difference_unit} |")
    lines.extend([
        "", "Between-patient differences are descriptive: "
        "the six policies and patients differ.",
        "The single day is a predetermined example, "
        "not a population estimate.",
        "Failures and finite simulator undershoots "
        "are retained in the paired table.",
    ])
    outputs[1].write_text("\n".join(lines) + "\n", encoding="utf-8")
    tir = table[table.metric == "pct_eu"]
    x = np.arange(len(tir))
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.bar(x - 0.2, tir.baseline, 0.4, label="Original intake")
    axis.bar(x + 0.2, tir.increased, 0.4, label="20% more carbohydrates")
    axis.set_xticks(x, tir.patient, rotation=20)
    axis.set_ylabel("Time in range 70–180 mg/dL (%)")
    axis.set_ylim(0, 100)
    axis.legend()
    fig.tight_layout()
    fig.savefig(outputs[2], dpi=160)
    plt.close(fig)
    example = run["settings"]
    patient = example["example_patient"]
    repeat = next(row["repeat"] for row in run["plan"]
                  if row["patient"] == patient)
    raw = (directory / "rollouts" / patient / f"seed{repeat}"
           / f"rollout_{example['example_rollout']:05d}")
    minutes = yaml.safe_load(ENV_CONFIG_PATH.read_text())["sample_minutes"]
    count = 1440 // minutes
    start = example["example_day"] * count
    fig, axis = plt.subplots(figsize=(10, 4))
    for condition, label in (("baseline", "Original intake"),
                             ("increased", "20% more carbohydrates")):
        frame = pd.read_csv(raw / f"{condition}.csv").iloc[start:start + count]
        if len(frame) != count:
            raise ValueError("Missing complete 24-hour example")
        axis.plot((np.arange(count) + 1) * minutes / 60, frame.bg, label=label)
    axis.axhspan(70, 180, color="green", alpha=0.1)
    axis.set(
        xlabel="Hours from start of example day",
        ylabel="True glucose (mg/dL)",
        title=f"Example only: {patient}, "
        f"rollout {example['example_rollout']}, "
        f"day {example['example_day'] + 1}",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(outputs[3], dpi=160)
    plt.close(fig)


def run_experiment(
    store: Path, directory: Path, workers: int = 1,
    rollouts: int | None = None, days: int | None = None,
    reuse_baseline: bool = True,
) -> Path:
    """Evaluate six frozen selections and preserve failed/original runs."""
    budget = evaluation_settings()
    rollouts = budget["rollouts"] if rollouts is None else rollouts
    days = budget["days"] if days is None else days
    for name, value in (("days", days), ("workers", workers)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    plan = load_plan(store)
    for row in plan:
        evaluation_seeds(row["patient"], row["repeat"], rollouts)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        **_provenance(), status="running", task="T16", days=days,
        rollouts=rollouts, workers=workers, settings=settings(),
        plan=[dict(row, checkpoint=str(row["checkpoint"])) for row in plan],
        t16_sha256={str(path.relative_to(ROOT)): _digest(path) for path in (
            Path(__file__), CONFIG_PATH, ROOT / "scripts/t16_evaluate.py",
            ROOT / "src/training.py", ROOT / "config/patients.yaml",
            ROOT / settings()["checkpoint_plan"],
        )},
        errors=[],
    )
    _json(directory / "run.json", manifest)
    rows = []
    start = time.perf_counter()
    try:
        jobs = []
        for row in plan:
            frozen = directory / "rollouts/inputs" / row["checkpoint"].name
            frozen.parent.mkdir(parents=True, exist_ok=True)
            with row["checkpoint"].open("rb") as source:
                with frozen.open("xb") as dest:
                    shutil.copyfileobj(source, dest)
            if _digest(frozen) != row["sha256"]:
                raise ValueError("Checkpoint changed while freezing input")
            jobs.extend(dict(
                row, checkpoint=frozen, directory=directory, rollout_id=i,
                days=days, torch_threads=budget["torch_threads_per_worker"],
                baseline_root=store / "results" if reuse_baseline else None,
            ) for i in range(rollouts))
        if workers == 1:
            for job in jobs:
                try:
                    rows.append(run_pair(job))
                except Exception as error:
                    manifest["errors"].append(dict(
                        patient=job["patient"], rollout_id=job["rollout_id"],
                        error=f"{type(error).__name__}: {error}",
                    ))
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                futures = {pool.submit(run_pair, job): job for job in jobs}
                for future in as_completed(futures):
                    job = futures[future]
                    try:
                        rows.append(future.result())
                    except Exception as error:
                        manifest["errors"].append(dict(
                            patient=job["patient"],
                            rollout_id=job["rollout_id"],
                            error=f"{type(error).__name__}: {error}",
                        ))
        if manifest["errors"]:
            count = len(manifest["errors"])
            raise RuntimeError(f"T16 failed for {count} pairs")
        ordered = pd.DataFrame(rows).sort_values(
            ["patient", "repeat", "rollout_id"],
        )
        ordered.to_csv(
            directory / "paired_rollouts.csv", index=False, mode="x")
        manifest["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        status = ("interrupted" if isinstance(error, KeyboardInterrupt)
                  else "failed")
        manifest.update(status=status,
                        error=f"{type(error).__name__}: {error}")
        pd.DataFrame(rows).to_csv(
            directory / "partial_pairs.csv", index=False, mode="x",
        )
        raise
    finally:
        manifest["wall_seconds"] = time.perf_counter() - start
        manifest["errors"].sort(
            key=lambda row: (row["patient"], row["rollout_id"]),
        )
        _json(directory / "run.json", manifest)
    write_report(directory)
    return directory
