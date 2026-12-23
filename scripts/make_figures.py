"""Regenerate the T13 figures from the saved results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.figures import (
    ROOT,
    figure_settings,
    risk_by_patient,
    selection_failures,
    training_curve,
    transfer_progress,
)
from src.tables import cohort_sources, load_rollouts, table_settings


NAMES = ("fig2_risk_no_ma", "fig3_risk_ma", "fig5a_training_curve",
         "fig5b_selection_failures", "fig6_transfer_progress")
COLORS = ("#12645f", "#b64420", "#4a5c92")
POINT_STYLE = dict(marker="o", markersize=2.5, linestyle="none", alpha=0.35)
# Points are spread horizontally so overlapping rollouts stay visible. The
# spread is cosmetic and seeded, so the figure is reproducible.
JITTER_SEED = 0


def _short(patient: str) -> str:
    """Shorten a patient label for a crowded axis."""
    group, number = patient.split("#")
    return f"{group[:5].capitalize()}#{number}"


def _risk_panel(
    points: pd.DataFrame, medians: pd.DataFrame, labels: dict[str, str],
    patients: list[str], title: str, path: Path,
) -> None:
    """Draw one Figure 2 or Figure 3 panel of per-patient risk."""
    figure = Figure(figsize=(10, 5), layout="constrained")
    axis = figure.subplots()
    width = 0.8 / len(labels)
    for index, (method, label) in enumerate(labels.items()):
        offset = width * (index - (len(labels) - 1) / 2)
        arm = points.loc[points["method"] == method]
        spread = np.random.default_rng(JITTER_SEED).uniform(
            -0.3 * width, 0.3 * width, len(arm)
        )
        axis.plot(arm["patient_index"] + offset + spread, arm["mean_risk"],
                  color=COLORS[index], label=label, **POINT_STYLE)
        median = medians.loc[medians["method"] == method]
        axis.hlines(median["median_risk"],
                    median["patient_index"] + offset - width / 2,
                    median["patient_index"] + offset + width / 2,
                    color=COLORS[index], linewidth=2)
    axis.set_yscale("log")
    axis.set(xlabel="Patient", ylabel="Mean Magni risk over a 10-day rollout",
             title=title, xticks=range(len(patients)))
    axis.set_xticklabels([_short(patient) for patient in patients])
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, markerscale=3)
    figure.savefig(path, dpi=160)


def _training_panel(curve: pd.DataFrame, patient: str, path: Path) -> None:
    """Draw Figure 5a: training and validation reward for one patient."""
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axis = figure.subplots()
    for (column, label), color in zip(
        (("training_reward", "Train"), ("validation_reward", "Validation")),
        COLORS,
    ):
        axis.plot(curve["epoch"], curve[column], color=color, label=label)
    axis.set(xlabel="Training epoch",
             ylabel="Average reward (negative Magni risk)",
             title=f"Training and validation reward, {patient} "
                   "(paper Figure 5a)")
    axis.set_yscale("symlog")
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(path, dpi=160)


def _selection_panel(
    frame: pd.DataFrame, labels: dict[str, str], path: Path
) -> None:
    """Draw Figure 5b: failure rate by checkpoint selection rule."""
    figure = Figure(figsize=(7, 4.5), layout="constrained")
    axis = figure.subplots()
    bars = axis.bar([labels[rule] for rule in frame["rule"]],
                    frame["failure_rate"], color=COLORS[0], width=0.6)
    axis.bar_label(bars, fmt="%.3f%%", padding=3)
    axis.set(xlabel="Validation selection method",
             ylabel="Catastrophic failure rate (%)",
             title="Failure rate by checkpoint selection, six targets "
                   "(paper Figure 5b)",
             ylim=(0, max(frame["failure_rate"].max(), 0.2) * 1.3))
    axis.tick_params(axis="x", labelrotation=15)
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=160)


def _transfer_panel(
    series: pd.DataFrame, selected: pd.DataFrame, labels: dict[str, str],
    path: Path,
) -> None:
    """Draw Figure 6: rollouts below the median PID risk by epoch."""
    figure = Figure(figsize=(8, 5), layout="constrained")
    axis = figure.subplots()
    for index, (method, label) in enumerate(labels.items()):
        arm = series.loc[series["method"] == method]
        axis.plot(arm["epoch"], arm["pct_below_pid_median"], marker="o",
                  color=COLORS[index], label=label)
        choice = selected.loc[selected["method"] == method]
        if not choice.empty:
            axis.axhline(float(choice["pct_below_pid_median"].iloc[0]),
                         color=COLORS[index], linestyle="--", linewidth=1,
                         label=f"{label} (selected checkpoint)")
    axis.set(xlabel="Epochs of patient-specific training",
             ylabel="Test rollouts below the patient's median PID risk (%)",
             title="Performance against PID by training epoch "
                   "(paper Figure 6)",
             ylim=(0, 100))
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(path, dpi=160)


def main() -> None:
    """Render every T13 figure, preserving any existing output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--cohort", default="core")
    args = parser.parse_args()
    paths = {name: args.output_dir / f"{name}.png" for name in NAMES}
    existing = sorted(str(path) for path in paths.values() if path.exists())
    if existing:
        raise FileExistsError(
            f"Preserve existing figures; choose a new path: {existing[0]}"
        )

    settings = figure_settings()
    tables = table_settings()
    patients = tables["cohorts"][args.cohort]
    rollouts = load_rollouts(
        cohort_sources(tables, args.cohort), patients=patients
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for name, key in (("fig2_risk_no_ma", "fig2"), ("fig3_risk_ma", "fig3")):
        panel = settings["risk_panels"][key]
        labels = {
            method: tables["methods"][method] for method in panel["methods"]
        }
        points, medians = risk_by_patient(
            rollouts, panel["methods"], patients
        )
        _risk_panel(points, medians, labels, patients, panel["title"],
                    paths[name])

    curve = settings["training_curve"]
    metrics = pd.read_csv(ROOT / "results/t08" / curve["run"] / "metrics.csv")
    _training_panel(training_curve(metrics), curve["patient"],
                    paths["fig5a_training_curve"])

    _selection_panel(
        selection_failures(ROOT / "results/rl_scratch/figure5b.csv"),
        settings["selection_rules"], paths["fig5b_selection_failures"],
    )

    series, selected = transfer_progress(
        ROOT / "results/rl_trans_by_epoch.csv"
    )
    _transfer_panel(series, selected,
                    settings["transfer_progress"]["methods"],
                    paths["fig6_transfer_progress"])

    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
