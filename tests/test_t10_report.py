"""Verify meal-aware T10 protocol and paired cohort reporting."""

import pandas as pd
import pytest

from scripts.t10_report import compare, validate_protocol
from src.evaluation import evaluation_seeds


def test_only_announced_full_horizons() -> None:
    """Reject incorrect controllers, mismatched sensor pairs or short tests."""
    patient = "child#002"
    seeds = evaluation_seeds(patient, 0, 100)
    record = dict(method="bb", patient=patient, repeat=0, days=10, rollouts=100,
                  announce_meals=True, test_seeds=seeds, status="complete",
                  sensor_seeds=[s + 1 for s in seeds], controller_factory=None)
    validate_protocol(record, patient, "bb")
    for change in (dict(days=1), dict(announce_meals=False), dict(status="running"),
                   dict(controller_factory="other"), dict(sensor_seeds=seeds)):
        with pytest.raises(ValueError):
            validate_protocol(dict(record, **change), patient, "bb")
    with pytest.raises(ValueError):
        validate_protocol(dict(record, method="rl_ma"), patient, "rl_ma")


def test_matched_comparison_preserves_adverse_results() -> None:
    """Pool individual rollouts and match both D009 seeds per patient."""
    common = pd.DataFrame(dict(patient=["child#002"] * 4, repeat=[0] * 4,
                               rollout_id=range(4), seed=[10, 12, 14, 16],
                               sensor_seed=[11, 13, 15, 17]))
    rl = common.assign(mean_risk=[1., 2., 5., 6.], pct_hypo=[0., 1., 2., 3.])
    bb = common.assign(mean_risk=[2., 3., 4., 5.], pct_hypo=[0., 0., 1., 2.])
    pid = common.assign(mean_risk=[7., 8., 9., 10.], pct_hypo=[0., 1., 1., 2.])
    comparisons = compare(rl, bb.iloc[::-1], pid)
    assert comparisons[0]["reference"] == "bb"
    assert comparisons[0]["median_risk_difference"] == 0
    assert comparisons[0]["mean_hypo_difference_pp"] == pytest.approx(0.75)
    assert comparisons[1]["median_risk_difference"] == -5
    for mismatch in (bb.head(3), pd.concat([bb, bb]),
                     bb.assign(sensor_seed=[11, 13, 15, 18])):
        with pytest.raises(ValueError):
            compare(rl, mismatch, pid)
