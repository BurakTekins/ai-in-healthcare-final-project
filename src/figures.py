"""Figure data preparation for T13."""

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/figures.yaml"


def figure_settings(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load the committed T13 figure configuration."""
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def risk_by_patient(
    rollouts: pd.DataFrame, methods: list[str], patients: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return every rollout risk and each method's per-patient median."""
    for method in methods:
        arm = rollouts.loc[rollouts["method"] == method]
        if arm.empty:
            raise ValueError(f"No rollouts loaded for method {method}")
        absent = sorted(set(patients) - set(arm["patient"]))
        if absent:
            raise ValueError(f"{method} has no rollouts for {absent[0]}")
    frame = rollouts.loc[
        rollouts["method"].isin(methods) & rollouts["patient"].isin(patients)
    ].copy()
    order = {patient: index for index, patient in enumerate(patients)}
    frame["patient_index"] = frame["patient"].map(order)
    frame["method_index"] = frame["method"].map(
        {method: index for index, method in enumerate(methods)}
    )
    frame = frame.sort_values(["patient_index", "method_index", "rollout_id"])
    medians = (
        frame.groupby(["patient_index", "patient", "method_index", "method"],
                      sort=True)["mean_risk"]
        .median().reset_index(name="median_risk")
        .sort_values(["patient_index", "method_index"])
    )
    return frame.reset_index(drop=True), medians.reset_index(drop=True)


def selection_failures(path: Path) -> pd.DataFrame:
    """Return the Figure 5b failure rates in configured rule order."""
    frame = pd.read_csv(path)
    rules = list(figure_settings()["selection_rules"])
    missing = set(rules) - set(frame["rule"])
    if missing:
        raise ValueError(f"Missing selection rules: {sorted(missing)}")
    frame = frame.set_index("rule").loc[rules].reset_index()
    return frame[["rule", "rollouts", "failures", "failure_rate",
                  "median_risk"]]


def training_curve(metrics: pd.DataFrame) -> pd.DataFrame:
    """Return average reward per epoch, which is the negated mean risk."""
    for column in ("epoch", "training_risk", "mean_risk"):
        if column not in metrics.columns:
            raise ValueError(f"Training metrics have no column {column}")
    return pd.DataFrame({
        "epoch": metrics["epoch"].to_numpy(),
        "training_reward": -metrics["training_risk"].to_numpy(),
        "validation_reward": -metrics["mean_risk"].to_numpy(),
    })


def transfer_progress(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the Figure 6 table into the epoch series and the selections."""
    frame = pd.read_csv(path)
    methods = list(figure_settings()["transfer_progress"]["methods"])
    missing = set(methods) - set(frame["method"])
    if missing:
        raise ValueError(f"Missing transfer methods: {sorted(missing)}")
    selected = frame.loc[frame["epoch"].astype(str) == "selected"].copy()
    series = frame.loc[frame["epoch"].astype(str) != "selected"].copy()
    series["epoch"] = series["epoch"].astype(int)
    series = series.sort_values(["method", "epoch"], ascending=[False, True])
    columns = ["method", "epoch", "rollouts", "median_risk", "failure_rate",
               "pct_below_pid_median"]
    return series[columns].reset_index(drop=True), selected[
        columns
    ].reset_index(drop=True)
