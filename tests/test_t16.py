"""Check the D013 intervention, pairing and frozen T09 inputs."""

import copy
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bgp.simglucose.simulation.scenario import CustomScenario
from src.env import BGEnv
from src.meals import meal_scenario
from src.metrics import rollout_metrics


def trace(glucose: list[float], carbs: list[float]) -> pd.DataFrame:
    """Build synthetic audit inputs, never experimental results."""
    return pd.DataFrame({
        "step": np.arange(len(glucose)),
        "time": pd.date_range("2018-01-02 00:05", periods=len(glucose),
                              freq="5min").astype(str),
        "bg": glucose, "cgm": glucose, "carbs": carbs,
        "insulin": 0.0, "reward": -1.0,
    })


def test_scale_once_without_mutating_source_or_adding_meals() -> None:
    """Scale only consumed grams; repeated queries cannot compound scaling."""
    from src.t16 import ScaledMealScenario

    start = datetime(2018, 1, 1)
    source = CustomScenario(start, [(8.0, 50.0), (12.0, 0.0)])
    scaled = ScaledMealScenario(source, 1.20)
    for _ in range(2):
        assert scaled.get_action(start + timedelta(hours=8)).meal == 60.0
        assert scaled.get_action(start + timedelta(hours=9)).meal == 0.0
        assert scaled.get_action(start + timedelta(hours=12)).meal == 0.0
    assert source.get_action(start + timedelta(hours=8)).meal == 50.0
    with pytest.raises(ValueError, match="already scaled"):
        ScaledMealScenario(scaled, 1.20)


@pytest.mark.parametrize("factor", [0, -1, float("nan"), float("inf"), True])
def test_invalid_scaling_is_rejected(factor: float) -> None:
    """Reject invalid multipliers before simulator construction."""
    from src.t16 import ScaledMealScenario

    with pytest.raises(ValueError):
        ScaledMealScenario(meal_scenario("adult#002", 2), factor)


def test_scaling_preserves_seeded_multiday_meal_times_and_counts() -> None:
    """Forward BGEnv reseeding through the adapter across midnight/reset."""
    from src.t16 import ScaledMealScenario

    baseline = meal_scenario("child#002", 4)
    increased = ScaledMealScenario(copy.deepcopy(baseline), 1.20)
    baseline.seed = increased.seed = 2033333
    baseline.reset()
    increased.reset()
    first = []
    for minute in range(3 * 1440):
        time = baseline.start_time + timedelta(minutes=minute)
        left = baseline.get_action(time).meal
        right = increased.get_action(time).meal
        assert right == pytest.approx(left * 1.20)
        assert bool(left) == bool(right)
        first.append(right)
    increased.reset()
    again = [increased.get_action(
        increased.start_time + timedelta(minutes=i)
    ).meal for i in range(3 * 1440)]
    assert first == again
    assert sum(first) > 0


def test_real_environment_preserves_initial_state_and_scales_consumption() -> None:
    """Verify the dose boundary and scenario copying with the real simulator."""
    from src.t16 import ScaledMealScenario

    seed = 2699993
    plan = meal_scenario("adult#002", seed)
    baseline = BGEnv("adult#002", seed, plan)
    increased = BGEnv("adult#002", seed, ScaledMealScenario(plan, 1.20))
    baseline.set_reward_mode("evaluation")
    increased.set_reward_mode("evaluation")
    left_obs, left = baseline.reset()
    right_obs, right = increased.reset()
    np.testing.assert_array_equal(left_obs, right_obs)
    assert left["seeds"] == right["seeds"]
    assert left["bg"] == right["bg"]
    total = 0.0
    for _ in range(288):
        _, _, _, _, left = baseline.step(0.0)
        _, _, _, _, right = increased.step(0.0)
        assert left["time"] == right["time"]
        assert right["carbs"] == pytest.approx(1.20 * left["carbs"])
        total += left["carbs"]
    assert total > 0


def test_paired_metrics_use_true_glucose_and_percentage_points() -> None:
    """Score full raw traces and compute increased minus baseline."""
    from src.t16 import paired_metrics

    baseline = trace([70.0, 180.0, 200.0], [0.0, 50.0, 0.0])
    increased = trace([80.0, 200.0, 250.0], [0.0, 60.0, 0.0])
    result = paired_metrics(baseline, increased, 3)
    assert result["mean_bg_baseline"] == 150.0
    assert result["mean_bg_increased"] == pytest.approx(530 / 3)
    assert result["pct_eu_difference"] == pytest.approx(-100 / 3)
    assert result["pct_hyper_difference"] == pytest.approx(100 / 3)
    assert result["mean_risk_baseline"] == pytest.approx(
        rollout_metrics(baseline.bg)["mean_risk"]
    )
    assert result["mean_risk_difference"] == pytest.approx(
        rollout_metrics(increased.bg)["mean_risk"]
        - rollout_metrics(baseline.bg)["mean_risk"]
    )


@pytest.mark.parametrize("corruption", [
    "horizon", "steps", "time", "carbs", "double_scale", "nonfinite",
])
def test_invalid_pairs_are_rejected(corruption: str) -> None:
    """Do not report unmatched meals, shortened horizons or invalid values."""
    from src.t16 import paired_metrics

    baseline = trace([100.0, 200.0, 150.0], [0.0, 50.0, 0.0])
    increased = trace([100.0, 220.0, 160.0], [0.0, 60.0, 0.0])
    if corruption == "horizon":
        increased = increased.iloc[:-1]
    elif corruption == "steps":
        increased.loc[1, "step"] = 0
    elif corruption == "time":
        increased.loc[1, "time"] = "2018-01-03 00:10:00"
    elif corruption == "carbs":
        increased.loc[0, "carbs"] = 2.0
    elif corruption == "double_scale":
        increased.loc[1, "carbs"] = 72.0
    else:
        increased.loc[1, "bg"] = np.nan
    with pytest.raises(ValueError):
        paired_metrics(baseline, increased, 3)


def test_finite_undershoots_remain_failures_and_are_not_clipped() -> None:
    """Retain D011 raw glucose and D012 failures in the extension audit."""
    from src.t16 import paired_metrics

    baseline = trace([-2.0, 100.0], [0.0, 50.0])
    increased = trace([100.0, 200.0], [0.0, 60.0])
    result = paired_metrics(baseline, increased, 2)
    assert result["mean_bg_baseline"] == 49.0
    assert result["failure_baseline"] is True
    assert result["negative_steps_baseline"] == 1
    assert np.isfinite(result["mean_risk_baseline"])


def test_plan_uses_only_six_released_target_checkpoints(tmp_path: Path) -> None:
    """The committed validation selections control the experiment inputs."""
    from src.t16 import load_plan

    root = Path(__file__).resolve().parents[1]
    plan = load_plan(tmp_path, verify=False)
    assert len(plan) == 6
    assert {row["patient"] for row in plan} == {
        f"{group}#{number:03d}" for group in ("child", "adolescent", "adult")
        for number in (2, 3)
    }
    original = json.loads(
        (root / "results/rl_scratch/checkpoint_plan.json").read_text()
    )
    for row in plan:
        match = next(item for item in original if item["patient"] == row["patient"]
                     and "released" in item["rules"])
        assert row["sha256"] == match["sha256"]
        assert row["epoch"] == match["epoch"]
        assert row["checkpoint"] == tmp_path / match["checkpoint"]
    with pytest.raises(FileNotFoundError):
        load_plan(tmp_path)


def test_checkpoint_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    """Never substitute a new or untrained model for a frozen selection."""
    from src.t16 import load_plan

    plan = load_plan(tmp_path, verify=False)
    for row in plan:
        row["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
        row["checkpoint"].write_bytes(b"incorrect weights")
    with pytest.raises(ValueError, match="checksum"):
        load_plan(tmp_path)


def test_summary_preserves_d011_median_risk() -> None:
    """Use mean glucose/time percentages, median rollout risk and explicit units."""
    from src.t16 import summarize_pairs

    rows = []
    for index, risk in enumerate([1.0, 2.0, 90.0]):
        row = {"patient": "child#002", "repeat": 0, "rollout_id": index}
        for metric in ("mean_bg", "pct_eu", "pct_hyper", "mean_risk"):
            row.update({f"{metric}_baseline": risk,
                        f"{metric}_increased": risk + 3,
                        f"{metric}_difference": 3.0})
        rows.append(row)
    summary = summarize_pairs(pd.DataFrame(rows))
    risk_row = summary.loc[summary.metric == "mean_risk"].iloc[0]
    glucose_row = summary.loc[summary.metric == "mean_bg"].iloc[0]
    assert risk_row.baseline == 2.0
    assert risk_row.increased == 5.0
    assert risk_row.difference == 3.0
    assert glucose_row.baseline == 31.0
    assert summary.loc[summary.metric == "pct_eu", "difference_unit"].item() == (
        "percentage points"
    )
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_pairs(pd.DataFrame(rows + rows))
