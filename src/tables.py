"""Table 1 assembly and significance tests for T12."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest, median_test

from src.metrics import ROLLOUT_COLUMNS, aggregate_metrics


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/tables.yaml"
KEY_COLUMNS = ("method", "patient", "repeat", "rollout_id")
PERCENT_COLUMNS = ("pct_eu", "pct_hypo", "pct_hyper")
METRIC_COLUMNS = ("mean_risk", *PERCENT_COLUMNS)
TABLE_COLUMNS = (
    "method", "label", "patients", "rollouts", "median_risk", "risk_q1",
    "risk_q3", "mean_pct_eu", "mean_pct_hypo", "mean_pct_hyper",
    "median_pct_eu", "median_pct_hypo", "median_pct_hyper", "min_bg",
    "failure_rate",
)


def table_settings(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load the committed T12 table configuration."""
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def cohort_sources(
    settings: Mapping[str, Any], cohort: str
) -> list[dict[str, Any]]:
    """Return the sources of the methods reported for one cohort."""
    methods = settings["cohort_methods"][cohort]
    return [
        source for source in settings["sources"]
        if source["method"] in methods
    ]


def check_coverage(rollouts: pd.DataFrame, expected: int) -> None:
    """Require every arm to cover the cohort's full patient count."""
    counts = rollouts.groupby("method")["patient"].nunique()
    short = [
        f"{method} has {count} of {expected} patients"
        for method, count in counts.items() if count != expected
    ]
    if short:
        raise ValueError(f"Incomplete cohort: {'; '.join(short)}")


def _read_table_source(source: Mapping[str, Any], root: Path) -> pd.DataFrame:
    """Read one audited per-rollout table and apply its filters."""
    path = root / source["path"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing rollout table: {source['path']}")
    frame = pd.read_csv(path)
    for column, value in (source.get("select") or {}).items():
        if column not in frame.columns:
            raise ValueError(f"{source['path']} has no column {column}")
        frame = frame.loc[frame[column].astype(str) == str(value)]
    for column, value in (source.get("select_contains") or {}).items():
        if column not in frame.columns:
            raise ValueError(f"{source['path']} has no column {column}")
        parts = frame[column].astype(str).str.split("|")
        frame = frame.loc[parts.apply(lambda items: str(value) in items)]
    return frame


def _read_t06_source(source: Mapping[str, Any], root: Path) -> pd.DataFrame:
    """Read the harness summary files written under one output root."""
    base = root / source["path"] / source["method"]
    if not base.is_dir():
        raise FileNotFoundError(f"Missing evaluation output: {source['path']}")
    frames = []
    for summary in sorted(base.glob("*/seed*/summary.csv")):
        frame = pd.read_csv(summary)
        frame["patient"] = summary.parent.parent.name
        frame["repeat"] = int(summary.parent.name.removeprefix("seed"))
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(
            f"No summary.csv under {source['path']}/{source['method']}"
        )
    return pd.concat(frames, ignore_index=True)


def load_rollouts(
    sources: Sequence[Mapping[str, Any]], root: Path = ROOT,
    patients: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load every configured arm as one tidy per-rollout frame."""
    root = Path(root)
    frames = []
    for source in sources:
        kind = source.get("kind", "table")
        if kind == "table":
            frame = _read_table_source(source, root)
        elif kind == "t06":
            frame = _read_t06_source(source, root)
        else:
            raise ValueError(f"Unknown source kind: {kind}")
        if patients is not None:
            frame = frame.loc[frame["patient"].isin(list(patients))]
        if frame.empty:
            raise ValueError(
                f"Source for {source['method']} selected no rollouts"
            )
        missing = set(ROLLOUT_COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(
                f"{source['method']} is missing columns: {sorted(missing)}"
            )
        frame = frame.copy()
        frame["method"] = source["method"]
        frames.append(frame[list(KEY_COLUMNS) + list(ROLLOUT_COLUMNS)])
    combined = pd.concat(frames, ignore_index=True)
    duplicated = combined.duplicated(subset=list(KEY_COLUMNS))
    if duplicated.any():
        keys = combined.loc[duplicated, list(KEY_COLUMNS)].head()
        raise ValueError(f"Duplicate rollouts in the inputs:\n{keys}")
    return combined


def _arm(rollouts: pd.DataFrame, method: str) -> pd.DataFrame:
    """Return one method's rollouts, or report that the arm is absent."""
    frame = rollouts.loc[rollouts["method"] == method]
    if frame.empty:
        raise ValueError(f"No rollouts loaded for method {method}")
    return frame


def table1(
    rollouts: pd.DataFrame, methods: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """Build our Table 1: one aggregated row per method."""
    labels = dict(methods or {})
    order = list(labels) if labels else sorted(rollouts["method"].unique())
    rows = []
    for method in order:
        frame = rollouts.loc[rollouts["method"] == method]
        if frame.empty:
            continue
        row = {"method": method, "label": labels.get(method, method),
               "patients": int(frame["patient"].nunique())}
        row.update(aggregate_metrics(frame[list(ROLLOUT_COLUMNS)]))
        for metric in PERCENT_COLUMNS:
            row[f"median_{metric}"] = float(frame[metric].median())
        rows.append(row)
    if not rows:
        raise ValueError("Table 1 requires at least one method with rollouts")
    return pd.DataFrame(rows)[list(TABLE_COLUMNS)]


def with_paper(
    table: pd.DataFrame, paper: Mapping[str, Mapping[str, float]]
) -> pd.DataFrame:
    """Add the published values and our signed difference from them."""
    compared = table.copy()
    fields = ("median_risk", "median_pct_eu", "median_pct_hypo",
              "median_pct_hyper", "failure_rate")
    for field in fields:
        published = [
            paper.get(method, {}).get(field, np.nan)
            for method in compared["method"]
        ]
        compared[f"paper_{field}"] = published
        compared[f"difference_{field}"] = compared[field] - compared[
            f"paper_{field}"
        ]
    return compared


def compare_metric(
    rollouts: pd.DataFrame, treatment: str, reference: str, metric: str
) -> dict[str, Any]:
    """Compare one continuous metric with Mood's median test."""
    if metric not in METRIC_COLUMNS:
        raise ValueError(f"Unsupported comparison metric: {metric}")
    left = _arm(rollouts, treatment)[metric].to_numpy(dtype=np.float64)
    right = _arm(rollouts, reference)[metric].to_numpy(dtype=np.float64)
    statistic, p_value = median_test(left, right)[:2]
    return {
        "test": "mood_median",
        "treatment": treatment,
        "reference": reference,
        "metric": metric,
        "treatment_rollouts": int(left.size),
        "reference_rollouts": int(right.size),
        "treatment_median": float(np.median(left)),
        "reference_median": float(np.median(right)),
        "difference": float(np.median(left) - np.median(right)),
        "statistic": float(statistic),
        "p_value": float(p_value),
    }


def compare_failures(
    rollouts: pd.DataFrame, treatment: str, reference: str
) -> dict[str, Any]:
    """Compare catastrophic failure counts with the binomial test."""
    left = _arm(rollouts, treatment)["failure"].to_numpy(dtype=bool)
    right = _arm(rollouts, reference)["failure"].to_numpy(dtype=bool)
    failures = int(left.sum()) + int(right.sum())
    expected = left.size / (left.size + right.size)
    p_value = None
    if failures:
        p_value = float(
            binomtest(int(left.sum()), failures, expected).pvalue
        )
    return {
        "test": "binomial",
        "treatment": treatment,
        "reference": reference,
        "metric": "failure",
        "treatment_rollouts": int(left.size),
        "reference_rollouts": int(right.size),
        "treatment_failures": int(left.sum()),
        "reference_failures": int(right.sum()),
        "treatment_rate": 100.0 * float(left.mean()),
        "reference_rate": 100.0 * float(right.mean()),
        "p_value": p_value,
    }


def run_comparisons(
    rollouts: pd.DataFrame, comparisons: Sequence[Mapping[str, Any]]
) -> pd.DataFrame:
    """Run every configured comparison, recording unavailable arms."""
    rows: list[dict[str, Any]] = []
    available = set(rollouts["method"].unique())
    for comparison in comparisons:
        treatment = comparison["treatment"]
        reference = comparison["reference"]
        absent = sorted({treatment, reference} - available)
        if absent:
            rows.append({
                "comparison": comparison["name"], "metric": "all",
                "treatment": treatment, "reference": reference,
                "status": "skipped", "p_value": None,
                "note": f"No rollouts loaded for method {absent[0]}",
            })
            continue
        metrics = list(comparison.get("metrics") or []) + ["failure"]
        for metric in metrics:
            record: dict[str, Any] = {
                "comparison": comparison["name"], "metric": metric,
                "treatment": treatment, "reference": reference,
            }
            try:
                if metric == "failure":
                    record.update(
                        compare_failures(rollouts, treatment, reference)
                    )
                else:
                    record.update(
                        compare_metric(rollouts, treatment, reference, metric)
                    )
                record["status"] = "tested"
            except ValueError as error:
                record["status"] = "skipped"
                record["note"] = str(error)
                record["p_value"] = None
            rows.append(record)
    return pd.DataFrame(rows)


def _format(value: Any) -> str:
    """Render one table cell without inventing precision."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def to_markdown(table: pd.DataFrame) -> str:
    """Render a table as GitHub-flavoured Markdown."""
    columns = list(table.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(_format(row[c]) for c in columns) + " |")
    return "\n".join(lines)
