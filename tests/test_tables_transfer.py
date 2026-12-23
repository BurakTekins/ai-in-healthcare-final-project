"""T12 tests for the transfer arm, like-for-like paper values and cohorts."""

import pandas as pd
import pytest

from src.tables import (
    check_coverage,
    cohort_sources,
    load_rollouts,
    table1,
    table_settings,
    with_paper,
)


PERCENTAGES = {"pct_eu", "pct_hypo", "pct_hyper"}


def _rollouts(method: str, patients: list[str]) -> pd.DataFrame:
    """Build three rollouts per patient with skewed percentages."""
    return pd.DataFrame([
        {
            "method": method, "patient": patient, "repeat": 0,
            "rollout_id": index, "mean_risk": 5.0, "pct_eu": 100.0 - hypo,
            "pct_hypo": hypo, "pct_hyper": 0.0, "min_bg": 60.0,
            "failure": False,
        }
        for patient in patients
        for index, hypo in enumerate([0.0, 1.0, 11.0])
    ])


def test_table_reports_mean_and_median_percentages() -> None:
    """The T03 means remain and medians are reported beside them."""
    row = table1(_rollouts("bb", ["child#002"])).iloc[0]

    assert row["mean_pct_hypo"] == pytest.approx(4.0)
    assert row["median_pct_hypo"] == pytest.approx(1.0)
    assert row["median_pct_eu"] == pytest.approx(99.0)
    assert row["median_pct_hyper"] == pytest.approx(0.0)


def test_paper_percentages_are_compared_with_medians() -> None:
    """The published percentages are medians, so ours must be too."""
    table = table1(_rollouts("bb", ["child#002"]))

    row = with_paper(table, {"bb": {"median_pct_hypo": 2.6}}).iloc[0]

    assert row["paper_median_pct_hypo"] == pytest.approx(2.6)
    assert row["difference_median_pct_hypo"] == pytest.approx(-1.6)
    assert "difference_mean_pct_hypo" not in row.index


def test_config_holds_published_transfer_row() -> None:
    """The RL-Trans values match Table 1 of Fox et al. (2020)."""
    settings = table_settings()

    assert settings["methods"]["rl_trans"] == "RL-Trans"
    assert settings["paper"]["rl_trans"] == {
        "median_risk": 6.83, "median_pct_eu": 71.91,
        "median_pct_hypo": 1.04, "median_pct_hyper": 26.60,
        "failure_rate": 0.22,
    }


def test_config_tests_risk_and_percentages_for_every_method_pair() -> None:
    """Each section 8 method comparison covers risk and percentages."""
    comparisons = {
        item["name"]: item for item in table_settings()["comparisons"]
    }

    for name in ("rl_ma_vs_bb", "rl_ma_vs_pid_ma", "rl_scratch_vs_pid",
                 "rl_trans_vs_rl_scratch"):
        assert set(comparisons[name]["metrics"]) == {"mean_risk"} | PERCENTAGES


def test_core_cohort_loads_selected_transfer_policies() -> None:
    """Core includes one selected T11 policy for each target."""
    settings = table_settings()
    sources = [
        source for source in cohort_sources(settings, "core")
        if source["method"] == "rl_trans"
    ]

    frame = load_rollouts(sources, patients=settings["cohorts"]["core"])

    assert len(frame) == 600
    assert (frame.groupby("patient").size() == 100).all()
    assert frame["mean_risk"].median() == pytest.approx(6.8473161214066405)
    assert int(frame["failure"].sum()) == 0


def test_all_cohort_contains_only_baselines() -> None:
    """The 30-patient table excludes the RL arms."""
    sources = cohort_sources(table_settings(), "all")

    assert [source["method"] for source in sources] == ["bb", "pid", "pid_ma"]


def test_coverage_rejects_incomplete_arm() -> None:
    """A partial arm must not be labelled as the full cohort."""
    rollouts = pd.concat([
        _rollouts("bb", ["child#001", "child#002"]),
        _rollouts("pid", ["child#001"]),
    ])

    with pytest.raises(ValueError, match="pid has 1 of 2 patients"):
        check_coverage(rollouts, 2)


def test_coverage_accepts_complete_arms() -> None:
    """Arms covering the whole cohort pass."""
    check_coverage(_rollouts("bb", ["child#001", "child#002"]), 2)
