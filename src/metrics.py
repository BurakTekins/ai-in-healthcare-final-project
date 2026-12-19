"""Shared Magni risk and evaluation metrics approved in D011 and D012."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numpy.typing import ArrayLike, NDArray

from bgp.simglucose.analysis.risk import magni_risk_index


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config/metrics.yaml"
ROLLOUT_COLUMNS = (
    "mean_risk", "pct_eu", "pct_hypo", "pct_hyper", "min_bg", "failure"
)


def _settings() -> dict[str, float]:
    """Load the approved glucose thresholds."""
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _readings(bg: ArrayLike) -> NDArray[np.float64]:
    """Validate a one-dimensional sequence of true glucose values."""
    values = np.asarray(bg, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Glucose must be a nonempty one-dimensional array")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Glucose readings must be finite and nonnegative")
    return values


def magni_risk(bg: ArrayLike) -> NDArray[np.float64]:
    """Return the released Magni risk for each true glucose reading."""
    return np.array(
        [float(magni_risk_index([value])) for value in _readings(bg)]
    )


def rollout_metrics(bg: ArrayLike) -> dict[str, Any]:
    """Summarize one rollout from its true glucose trajectory."""
    values = _readings(bg)
    settings = _settings()
    hypo = values < settings["euglycemic_low"]
    hyper = values > settings["euglycemic_high"]
    minimum = float(values.min())
    return {
        "mean_risk": float(magni_risk(values).mean()),
        "pct_eu": 100.0 * float((~hypo & ~hyper).mean()),
        "pct_hypo": 100.0 * float(hypo.mean()),
        "pct_hyper": 100.0 * float(hyper.mean()),
        "min_bg": minimum,
        "failure": minimum < settings["failure_limit"],
    }


def aggregate_metrics(
    rollouts: pd.DataFrame | Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Aggregate rollout summaries across a method, patient and seed."""
    frame = pd.DataFrame(rollouts)
    if frame.empty:
        raise ValueError("Aggregation requires at least one rollout")
    missing = set(ROLLOUT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing rollout columns: {sorted(missing)}")
    risk = frame["mean_risk"].to_numpy(dtype=np.float64)
    return {
        "rollouts": int(len(frame)),
        "median_risk": float(np.median(risk)),
        "risk_q1": float(np.percentile(risk, 25)),
        "risk_q3": float(np.percentile(risk, 75)),
        "mean_pct_eu": float(frame["pct_eu"].mean()),
        "mean_pct_hypo": float(frame["pct_hypo"].mean()),
        "mean_pct_hyper": float(frame["pct_hyper"].mean()),
        "min_bg": float(frame["min_bg"].min()),
        "failure_rate": 100.0 * float(frame["failure"].mean()),
    }
