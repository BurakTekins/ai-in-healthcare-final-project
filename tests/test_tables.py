"""T12 tests for Table 1 assembly and the required significance tests."""

from pathlib import Path

import pandas as pd
import pytest
from scipy.stats import binomtest, median_test

from src.tables import (
    compare_failures,
    compare_metric,
    load_rollouts,
    run_comparisons,
    table1,
    table_settings,
    to_markdown,
    with_paper,
)


def _rollout_rows(method: str, patient: str, risks: list[float],
                  failures: list[bool] | None = None) -> list[dict]:
    """Build tidy per-rollout rows with the shared summary columns."""
    flags = failures if failures is not None else [False] * len(risks)
    return [
        {
            "method": method,
            "patient": patient,
            "repeat": 0,
            "rollout_id": index,
            "mean_risk": risk,
            "pct_eu": 70.0,
            "pct_hypo": 2.0,
            "pct_hyper": 28.0,
            "min_bg": 4.0 if flag else 60.0,
            "failure": flag,
        }
        for index, (risk, flag) in enumerate(zip(risks, flags))
    ]


def _write_table(path: Path, rows: list[dict]) -> None:
    """Write tidy rollout rows as a CSV source."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_config_lists_required_sections() -> None:
    """The committed configuration defines every section T12 consumes."""
    settings = table_settings()
    for section in ("cohorts", "sources", "methods", "paper", "comparisons"):
        assert section in settings
    assert settings["cohorts"]["core"] == [
        "child#002", "child#003", "adolescent#002",
        "adolescent#003", "adult#002", "adult#003",
    ]


def test_load_table_source_applies_filters(tmp_path: Path) -> None:
    """Exact and pipe-separated filters select the requested rollouts."""
    rows = _rollout_rows("rl", "child#002", [1.0, 2.0])
    for row in rows:
        row["role"] = "target"
        row["rules"] = "released|strict"
    other = _rollout_rows("rl", "child#001", [9.0])
    for row in other:
        row["role"] = "source"
        row["rules"] = "released"
    final = _rollout_rows("rl", "child#002", [5.0])
    for row in final:
        row["role"] = "target"
        row["rules"] = "final"
        row["rollout_id"] = 7
    _write_table(tmp_path / "rollouts.csv", rows + other + final)
    sources = [{
        "method": "rl_scratch",
        "kind": "table",
        "path": "rollouts.csv",
        "select": {"role": "target"},
        "select_contains": {"rules": "released"},
    }]

    frame = load_rollouts(sources, root=tmp_path)

    assert list(frame["method"].unique()) == ["rl_scratch"]
    assert sorted(frame["mean_risk"]) == [1.0, 2.0]


def test_load_applies_patient_cohort(tmp_path: Path) -> None:
    """A cohort restricts the loaded rollouts to its patients."""
    rows = _rollout_rows("bb", "child#002", [1.0]) + \
        _rollout_rows("bb", "adult#009", [2.0])
    _write_table(tmp_path / "rollouts.csv", rows)
    sources = [{"method": "bb", "kind": "table", "path": "rollouts.csv"}]

    frame = load_rollouts(sources, root=tmp_path, patients=["child#002"])

    assert list(frame["patient"].unique()) == ["child#002"]


def test_load_t06_source_reads_summary_files(tmp_path: Path) -> None:
    """Harness output directories load with method, patient and repeat."""
    for patient in ("child#002", "adult#002"):
        directory = tmp_path / "out" / "bb" / patient / "seed0"
        directory.mkdir(parents=True)
        frame = pd.DataFrame(_rollout_rows("bb", patient, [3.0, 4.0]))
        frame = frame.drop(columns=["method", "patient", "repeat"])
        frame.to_csv(directory / "summary.csv", index=False)
    sources = [{"method": "bb", "kind": "t06", "path": "out"}]

    frame = load_rollouts(sources, root=tmp_path)

    assert len(frame) == 4
    assert set(frame["patient"]) == {"child#002", "adult#002"}
    assert set(frame["repeat"]) == {0}


def test_load_rejects_duplicate_rollouts(tmp_path: Path) -> None:
    """The same rollout must not enter a table twice."""
    rows = _rollout_rows("bb", "child#002", [1.0])
    _write_table(tmp_path / "rollouts.csv", rows + rows)
    sources = [{"method": "bb", "kind": "table", "path": "rollouts.csv"}]

    with pytest.raises(ValueError, match="Duplicate"):
        load_rollouts(sources, root=tmp_path)


def test_load_reports_missing_source(tmp_path: Path) -> None:
    """A missing input file is an error, never a silently empty arm."""
    sources = [{"method": "bb", "kind": "table", "path": "absent.csv"}]

    with pytest.raises(FileNotFoundError):
        load_rollouts(sources, root=tmp_path)


def test_load_rejects_empty_selection(tmp_path: Path) -> None:
    """A filter that matches nothing is an error."""
    rows = _rollout_rows("bb", "child#002", [1.0])
    for row in rows:
        row["role"] = "target"
    _write_table(tmp_path / "rollouts.csv", rows)
    sources = [{
        "method": "bb", "kind": "table", "path": "rollouts.csv",
        "select": {"role": "source"},
    }]

    with pytest.raises(ValueError, match="no rollouts"):
        load_rollouts(sources, root=tmp_path)


def test_table1_matches_hand_computed_values() -> None:
    """Median, quartiles, percentages and failure rate follow D011."""
    rows = _rollout_rows(
        "bb", "child#002", [1.0, 2.0, 3.0, 4.0], [False, False, False, True]
    )

    table = table1(pd.DataFrame(rows))

    row = table.loc[table["method"] == "bb"].iloc[0]
    assert row["rollouts"] == 4
    assert row["median_risk"] == pytest.approx(2.5)
    assert row["risk_q1"] == pytest.approx(1.75)
    assert row["risk_q3"] == pytest.approx(3.25)
    assert row["mean_pct_eu"] == pytest.approx(70.0)
    assert row["failure_rate"] == pytest.approx(25.0)
    assert row["patients"] == 1


def test_table1_orders_and_labels_methods() -> None:
    """Rows follow the configured report order and carry their labels."""
    rows = _rollout_rows("rl_ma", "child#002", [1.0]) + \
        _rollout_rows("bb", "child#002", [2.0])
    methods = {"bb": "BB", "rl_ma": "RL-MA"}

    table = table1(pd.DataFrame(rows), methods=methods)

    assert list(table["method"]) == ["bb", "rl_ma"]
    assert list(table["label"]) == ["BB", "RL-MA"]


def test_with_paper_adds_published_values_and_differences() -> None:
    """Published numbers appear beside ours with the signed difference."""
    rows = _rollout_rows("bb", "child#002", [10.0, 10.0])
    table = table1(pd.DataFrame(rows))

    compared = with_paper(table, {"bb": {"median_risk": 8.34}})

    row = compared.iloc[0]
    assert row["paper_median_risk"] == pytest.approx(8.34)
    assert row["difference_median_risk"] == pytest.approx(1.66)


def test_with_paper_leaves_unpublished_methods_blank() -> None:
    """A method the paper does not report gets no invented value."""
    rows = _rollout_rows("rl_scratch_final", "child#002", [5.0])
    table = table1(pd.DataFrame(rows))

    compared = with_paper(table, {"bb": {"median_risk": 8.34}})

    assert pd.isna(compared.iloc[0]["paper_median_risk"])


def test_compare_metric_matches_scipy_median_test() -> None:
    """Mood's median test reproduces SciPy's statistic and p-value."""
    treatment = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    reference = [8.0, 8.5, 9.0, 9.5, 10.0, 10.5]
    rows = _rollout_rows("rl_ma", "child#002", treatment) + \
        _rollout_rows("bb", "child#002", reference)
    expected = median_test(treatment, reference)

    result = compare_metric(pd.DataFrame(rows), "rl_ma", "bb", "mean_risk")

    assert result["test"] == "mood_median"
    assert result["statistic"] == pytest.approx(expected[0])
    assert result["p_value"] == pytest.approx(expected[1])
    assert result["treatment_median"] == pytest.approx(2.25)
    assert result["reference_median"] == pytest.approx(9.25)
    assert result["difference"] == pytest.approx(-7.0)
    assert result["p_value"] < 0.05


def test_compare_metric_on_identical_arms_is_not_significant() -> None:
    """Identical distributions give no evidence of a difference."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    rows = _rollout_rows("rl_ma", "child#002", values) + \
        _rollout_rows("bb", "child#002", values)

    result = compare_metric(pd.DataFrame(rows), "rl_ma", "bb", "mean_risk")

    assert result["p_value"] > 0.05
    assert result["difference"] == pytest.approx(0.0)


def test_compare_failures_matches_binomial_test() -> None:
    """Failure counts are compared with the binomial test."""
    rows = _rollout_rows(
        "rl_ma", "child#002", [1.0] * 4, [True, True, False, False]
    ) + _rollout_rows("bb", "child#002", [1.0] * 4, [False] * 4)
    expected = binomtest(2, 2, 0.5)

    result = compare_failures(pd.DataFrame(rows), "rl_ma", "bb")

    assert result["test"] == "binomial"
    assert result["treatment_failures"] == 2
    assert result["reference_failures"] == 0
    assert result["treatment_rate"] == pytest.approx(50.0)
    assert result["reference_rate"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(expected.pvalue)


def test_compare_failures_without_any_failure_has_no_p_value() -> None:
    """With no failures in either arm the test is undefined, not zero."""
    rows = _rollout_rows("rl_ma", "child#002", [1.0, 2.0]) + \
        _rollout_rows("bb", "child#002", [1.0, 2.0])

    result = compare_failures(pd.DataFrame(rows), "rl_ma", "bb")

    assert result["p_value"] is None
    assert result["treatment_failures"] == 0


def test_compare_metric_requires_both_arms() -> None:
    """A missing arm is reported instead of being compared with itself."""
    rows = _rollout_rows("rl_ma", "child#002", [1.0, 2.0])

    with pytest.raises(ValueError, match="rl_trans"):
        compare_metric(pd.DataFrame(rows), "rl_trans", "rl_ma", "mean_risk")


def test_run_comparisons_covers_every_configured_pair() -> None:
    """Each configured comparison yields a risk row and a failure row."""
    rows = _rollout_rows("rl_ma", "child#002", [1.0, 2.0, 3.0, 4.0]) + \
        _rollout_rows("bb", "child#002", [5.0, 6.0, 7.0, 8.0])
    comparisons = [{
        "name": "rl_ma_vs_bb", "treatment": "rl_ma", "reference": "bb",
        "metrics": ["mean_risk", "pct_hypo"],
    }]

    table = run_comparisons(pd.DataFrame(rows), comparisons)

    assert list(table["comparison"].unique()) == ["rl_ma_vs_bb"]
    assert set(table["metric"]) == {"mean_risk", "pct_hypo", "failure"}
    assert len(table) == 3


def test_run_comparisons_skips_pairs_without_data() -> None:
    """An unavailable arm is recorded as skipped, never dropped silently."""
    rows = _rollout_rows("rl_ma", "child#002", [1.0, 2.0])
    comparisons = [{
        "name": "rl_trans_vs_rl_scratch", "treatment": "rl_trans",
        "reference": "rl_scratch", "metrics": ["mean_risk"],
    }]

    table = run_comparisons(pd.DataFrame(rows), comparisons)

    assert list(table["status"]) == ["skipped"]
    assert table.iloc[0]["p_value"] is None or pd.isna(table.iloc[0]["p_value"])


def test_markdown_table_renders_rows_and_header() -> None:
    """The Markdown table lists a header and one row per method."""
    rows = _rollout_rows("bb", "child#002", [1.0, 2.0])
    table = table1(pd.DataFrame(rows))

    text = to_markdown(table)

    lines = text.splitlines()
    assert lines[0].startswith("|")
    assert lines[1].startswith("| ---")
    assert any("bb" in line for line in lines[2:])
    assert len(lines) == 3
