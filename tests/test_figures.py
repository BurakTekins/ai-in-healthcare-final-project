"""T13 tests for the figure data preparation and the rendering command."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.figures import (
    ROOT,
    figure_settings,
    risk_by_patient,
    selection_failures,
    training_curve,
    transfer_progress,
)


def _rollouts() -> pd.DataFrame:
    """Two methods over two patients with distinct medians."""
    rows = []
    for method, offset in (("pid", 0.0), ("rl_scratch", 10.0)):
        for patient, scale in (("adult#002", 1.0), ("child#002", 2.0)):
            for index, risk in enumerate([1.0, 2.0, 6.0]):
                rows.append({
                    "method": method, "patient": patient, "repeat": 0,
                    "rollout_id": index, "mean_risk": offset + scale * risk,
                    "pct_eu": 70.0, "pct_hypo": 2.0, "pct_hyper": 28.0,
                    "min_bg": 60.0, "failure": False,
                })
    return pd.DataFrame(rows)


def test_settings_define_both_risk_panels() -> None:
    """Figures 2 and 3 split the methods by meal announcement."""
    panels = figure_settings()["risk_panels"]

    assert panels["fig2"]["methods"] == ["pid", "rl_scratch", "rl_trans"]
    assert panels["fig3"]["methods"] == ["bb", "pid_ma", "rl_ma"]


def test_risk_by_patient_keeps_every_rollout_and_median() -> None:
    """Each rollout is a point and each method/patient has its median."""
    points, medians = risk_by_patient(
        _rollouts(), ["pid", "rl_scratch"],
        ["child#002", "adult#002"],
    )

    assert len(points) == 12
    assert list(medians["patient"].unique()) == ["child#002", "adult#002"]
    child = medians.loc[medians["patient"] == "child#002"]
    assert child.loc[child["method"] == "pid", "median_risk"].iloc[0] == 4.0
    assert child.loc[
        child["method"] == "rl_scratch", "median_risk"
    ].iloc[0] == 14.0


def test_risk_by_patient_rejects_unavailable_method() -> None:
    """A method with no rollouts is reported, not silently dropped."""
    with pytest.raises(ValueError, match="rl_trans"):
        risk_by_patient(_rollouts(), ["pid", "rl_trans"], ["child#002"])


def test_risk_by_patient_rejects_unavailable_patient() -> None:
    """A patient missing from an arm is reported."""
    with pytest.raises(ValueError, match="adult#003"):
        risk_by_patient(_rollouts(), ["pid"], ["adult#003"])


def test_selection_failures_follow_the_configured_rule_order() -> None:
    """Figure 5b orders the rules from weakest to strongest selection."""
    frame = selection_failures(ROOT / "results/rl_scratch/figure5b.csv")

    assert list(frame["rule"]) == [
        "final", "minimum_risk", "strict", "released",
    ]
    assert frame["failure_rate"].max() <= 100.0
    assert (frame["rollouts"] == 600).all()


def test_training_curve_reports_reward_as_negative_risk() -> None:
    """Figure 5a plots average reward, so risk is negated once."""
    metrics = pd.DataFrame({
        "epoch": [1, 2], "training_risk": [10.0, 4.0],
        "mean_risk": [20.0, 5.0],
    })

    curve = training_curve(metrics)

    assert list(curve["epoch"]) == [1, 2]
    assert list(curve["training_reward"]) == [-10.0, -4.0]
    assert list(curve["validation_reward"]) == [-20.0, -5.0]


def test_transfer_progress_separates_epochs_from_selection() -> None:
    """Figure 6 plots the epoch series and keeps the selected policies apart."""
    series, selected = transfer_progress(
        ROOT / "results/rl_trans_by_epoch.csv"
    )

    assert list(series.loc[series["method"] == "rl_trans", "epoch"]) == [
        0, 5, 10, 25, 50
    ]
    assert list(series.loc[series["method"] == "rl_scratch", "epoch"]) == [
        5, 10, 25, 50
    ]
    assert set(selected["method"]) == {"rl_trans", "rl_scratch"}
    assert selected.loc[
        selected["method"] == "rl_trans", "pct_below_pid_median"
    ].iloc[0] == pytest.approx(39.0)


def test_make_figures_writes_every_panel(tmp_path: Path) -> None:
    """One command regenerates all five figures from saved results."""
    result = subprocess.run(
        [sys.executable, "-m", "scripts.make_figures",
         "--output-dir", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stderr
    for name in ("fig2_risk_no_ma", "fig3_risk_ma", "fig5a_training_curve",
                 "fig5b_selection_failures", "fig6_transfer_progress"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_make_figures_preserves_existing_output(tmp_path: Path) -> None:
    """An existing figure is never overwritten without a new path."""
    (tmp_path / "fig2_risk_no_ma.png").write_bytes(b"keep")

    result = subprocess.run(
        [sys.executable, "-m", "scripts.make_figures",
         "--output-dir", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )

    assert result.returncode != 0
    assert (tmp_path / "fig2_risk_no_ma.png").read_bytes() == b"keep"
