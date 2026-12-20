"""Check D011 and D012 when the simulator crosses zero."""

import pytest

from src.metrics import rollout_metrics
from src.training import trajectory_metrics


def test_negative_readings_keep_raw_extrema_and_all_steps() -> None:
    """An invalid physiological trajectory still counts as a failure."""
    readings = [70.0, -0.004, 0.0, 180.0, 201.0]
    result = trajectory_metrics(readings)
    assert result["min_bg"] == -0.004
    assert result["negative_steps"] == 1
    assert result["failure"] is True
    assert result["pct_hypo"] == 40.0
    assert result["pct_eu"] == 40.0
    assert result["pct_hyper"] == 20.0
    assert result["mean_risk"] == rollout_metrics(
        [70.0, 1.0, 1.0, 180.0, 201.0]
    )["mean_risk"]
    assert readings[1] == -0.004


def test_nonnegative_trajectory_matches_shared_metrics() -> None:
    """Keep the T03 results on its full input domain."""
    readings = [0.0, 0.5, 65.0, 140.0, 200.0]
    assert trajectory_metrics(readings) == {
        **rollout_metrics(readings), "negative_steps": 0,
    }


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_trajectory_still_stops(value: float) -> None:
    """Reject nonfinite samples even alongside a negative reading."""
    with pytest.raises(ValueError):
        trajectory_metrics([-0.1, value])
