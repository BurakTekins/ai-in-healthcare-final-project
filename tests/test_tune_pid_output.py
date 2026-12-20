"""Keep selected-gain exports append-only and paper references complete."""

import csv
from pathlib import Path

import pandas as pd
import pytest


def test_selected_gains_append_without_replacing_prior_runs(
    tmp_path: Path,
) -> None:
    """Export actual selections separately from the published reference gains."""
    from scripts.tune_pid import append_selected_gains

    output = tmp_path / "pid_gains.csv"
    selected = {
        "method": "pid", "patient": "adult#001", "repeat": 0,
        "kp": -1e-4, "ki": -1e-6, "kd": -1e-3, "setpoint": 140,
        "validation_median_risk": 2.0, "validation_rollouts": 3,
        "validation_seeds": [1666660, 1666662, 1666664],
        "days": 10, "search_rounds": 3,
    }
    append_selected_gains(selected, output, "runs/first", "revision1")
    prior = output.read_bytes()
    append_selected_gains(selected, output, "runs/second", "revision2")
    assert output.read_bytes().startswith(prior)
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["source_run"] for row in rows] == ["runs/first", "runs/second"]
    assert rows[0]["kp"] == "-0.0001"


def test_incompatible_gains_export_is_preserved(tmp_path: Path) -> None:
    """Reject schema mismatches before appending or modifying the file."""
    from scripts.tune_pid import append_selected_gains

    output = tmp_path / "pid_gains.csv"
    output.write_text("unrelated,data\n1,2\n", encoding="utf-8")
    previous = output.read_bytes()
    with pytest.raises(ValueError, match="schema"):
        append_selected_gains({"method": "pid"}, output, "run", "revision")
    assert output.read_bytes() == previous


def test_reference_tables_cover_all_patients_for_both_methods() -> None:
    """Keep Tables 4 and 5 distinct, finite and labelled as published values."""
    from src.pid_tuning import PAPER_GAINS_PATH

    frame = pd.read_csv(PAPER_GAINS_PATH)
    patients = {
        f"{group}#{number:03d}" for group in ("child", "adolescent", "adult")
        for number in range(1, 11)
    }
    assert len(frame) == 60
    for method, table in (("pid", 4), ("pid_ma", 5)):
        selected = frame[frame["method"] == method]
        assert set(selected["patient"]) == patients
        assert selected["patient"].is_unique
        assert (selected["table"] == table).all()
        assert (selected[["kp", "ki", "kd"]] < 0).all().all()
