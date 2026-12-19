"""Verify the shared Magni risk and evaluation metrics against D011."""

import numpy as np
import pandas as pd
import pytest

from bgp.simglucose.analysis.risk import magni_risk_index

from src.metrics import aggregate_metrics, magni_risk, rollout_metrics


EUGLYCEMIC_LOW = 70.0
EUGLYCEMIC_HIGH = 180.0
FAILURE_LIMIT = 5.0


def reference_risk(bg: float) -> float:
    """Calculate Magni risk independently of upstream, using D011 values."""
    return 10 * (3.5506 * (np.log(max(bg, 1.0)) ** 0.8353 - 3.7932)) ** 2


@pytest.mark.parametrize(
    "bg", [0.5, 1.0, 4.99, 5.0, 10.0, 39.9, 70.0, 100.0, 138.9, 180.0,
           250.0, 400.0, 999.9, 1000.0]
)
def test_risk_matches_upstream_and_formula(bg: float) -> None:
    """Reproduce the released risk for single readings across the range."""
    risk = magni_risk([bg])
    assert risk.shape == (1,)
    assert risk[0] == pytest.approx(magni_risk_index([bg]))
    assert risk[0] == pytest.approx(reference_risk(bg))


def test_risk_is_elementwise_and_preserves_order() -> None:
    """Score every reading, not only the last one as upstream does."""
    readings = [250.0, 70.0, 100.0]
    risk = magni_risk(readings)
    assert risk.shape == (3,)
    for value, bg in zip(risk, readings):
        assert value == pytest.approx(magni_risk_index([bg]))


def test_published_reference_points_and_minimum() -> None:
    """Confirm the paper's risk(70) = risk(280) = 25 anchor points."""
    assert magni_risk([70.0])[0] == pytest.approx(25, abs=0.5)
    assert magni_risk([280.0])[0] == pytest.approx(25, abs=0.5)
    grid = np.linspace(50, 400, 35001)
    risk = magni_risk(grid)
    assert risk.min() == pytest.approx(0, abs=1e-3)
    assert 130 < grid[risk.argmin()] < 145
    assert (risk >= 0).all()
    assert magni_risk([40.0])[0] > magni_risk([400.0])[0]


def test_risk_clamps_logarithm_without_hiding_low_glucose() -> None:
    """Clamp only inside the logarithm, as required by D011."""
    assert magni_risk([0.1])[0] == pytest.approx(magni_risk([1.0])[0])
    metrics = rollout_metrics([0.1, 200.0])
    assert metrics["min_bg"] == pytest.approx(0.1)
    assert metrics["failure"] is True


def test_rollout_metrics_on_mixed_readings() -> None:
    """Report risk, time in each band, minimum and failure for one rollout."""
    readings = [69.0, 70.0, 120.0, 180.0, 181.0]
    metrics = rollout_metrics(readings)
    assert metrics["mean_risk"] == pytest.approx(
        float(np.mean([reference_risk(bg) for bg in readings]))
    )
    assert metrics["pct_hypo"] == pytest.approx(20.0)
    assert metrics["pct_eu"] == pytest.approx(60.0)
    assert metrics["pct_hyper"] == pytest.approx(20.0)
    assert metrics["min_bg"] == pytest.approx(69.0)
    assert metrics["failure"] is False
    assert sum(
        metrics[key] for key in ("pct_eu", "pct_hypo", "pct_hyper")
    ) == pytest.approx(100.0)


def test_mean_risk_is_not_the_risk_of_mean_glucose() -> None:
    """Average step risks, as D011 requires for rollout aggregation."""
    readings = [50.0, 250.0]
    metrics = rollout_metrics(readings)
    assert metrics["mean_risk"] == pytest.approx(
        (reference_risk(50.0) + reference_risk(250.0)) / 2
    )
    assert metrics["mean_risk"] != pytest.approx(reference_risk(150.0))


@pytest.mark.parametrize(
    "readings,expected",
    [
        ([80.0, 150.0, 179.9], {"pct_eu": 100.0, "failure": False}),
        ([69.9, 20.0, 60.0], {"pct_hypo": 100.0, "failure": False}),
        ([180.1, 300.0, 999.0], {"pct_hyper": 100.0, "failure": False}),
        ([4.99, 120.0], {"failure": True}),
        ([5.0, 120.0], {"failure": False}),
    ],
)
def test_band_and_failure_edge_cases(
    readings: list[float], expected: dict[str, float]
) -> None:
    """Treat band and failure thresholds exactly as the paper defines them."""
    metrics = rollout_metrics(readings)
    for key, value in expected.items():
        assert metrics[key] == value


def test_aggregate_metrics_match_hand_calculation() -> None:
    """Summarize rollouts with median, IQR, mean percentages and failures."""
    rollouts = pd.DataFrame(
        [
            rollout_metrics([60.0, 120.0, 200.0]),
            rollout_metrics([120.0, 120.0, 120.0]),
            rollout_metrics([4.0, 120.0, 400.0]),
            rollout_metrics([90.0, 150.0, 210.0]),
        ]
    )
    summary = aggregate_metrics(rollouts)
    risks = sorted(rollouts["mean_risk"])
    assert summary["median_risk"] == pytest.approx((risks[1] + risks[2]) / 2)
    assert summary["risk_q1"] == pytest.approx(
        float(np.percentile(risks, 25))
    )
    assert summary["risk_q3"] == pytest.approx(
        float(np.percentile(risks, 75))
    )
    assert summary["risk_q1"] <= summary["median_risk"] <= summary["risk_q3"]
    assert summary["mean_pct_eu"] == pytest.approx(
        float(rollouts["pct_eu"].mean())
    )
    assert summary["mean_pct_hypo"] == pytest.approx(
        float(rollouts["pct_hypo"].mean())
    )
    assert summary["mean_pct_hyper"] == pytest.approx(
        float(rollouts["pct_hyper"].mean())
    )
    assert summary["failure_rate"] == pytest.approx(25.0)
    assert summary["rollouts"] == 4


def test_aggregate_metrics_accepts_rollout_records() -> None:
    """Accept the mapping rows that the evaluation harness collects."""
    records = [rollout_metrics([120.0]), rollout_metrics([300.0])]
    summary = aggregate_metrics(records)
    assert summary["rollouts"] == 2
    assert summary["failure_rate"] == pytest.approx(0.0)


@pytest.mark.parametrize("readings", [[], [[120.0, 130.0]]])
def test_invalid_rollout_shapes_are_rejected(readings: object) -> None:
    """Require a nonempty one-dimensional sequence of readings."""
    with pytest.raises(ValueError):
        rollout_metrics(readings)
    with pytest.raises(ValueError):
        magni_risk(readings)


@pytest.mark.parametrize("bg", [float("nan"), float("inf"), -1.0])
def test_invalid_readings_are_rejected(bg: float) -> None:
    """Reject nonfinite or negative glucose instead of scoring it."""
    with pytest.raises(ValueError):
        magni_risk([120.0, bg])
    with pytest.raises(ValueError):
        rollout_metrics([120.0, bg])


def test_aggregate_metrics_rejects_empty_and_incomplete_input() -> None:
    """Fail explicitly rather than summarize missing rollout columns."""
    with pytest.raises(ValueError):
        aggregate_metrics(pd.DataFrame())
    with pytest.raises(ValueError):
        aggregate_metrics(pd.DataFrame([{"mean_risk": 1.0}]))
