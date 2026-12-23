"""Check Figure 6 pairing and checkpoint reuse."""

import pandas as pd
import pytest

from scripts.t11_evaluate import compare, epoch_plan


def test_reuse_selected_epoch() -> None:
    """Measure each distinct policy once and retain its selection role."""
    assert epoch_plan(10) == [0, 5, 10, 25, 50]
    assert epoch_plan(7) == [0, 5, 7, 10, 25, 50]
    for invalid in (0, 51):
        with pytest.raises(ValueError):
            epoch_plan(invalid)


def test_pid_comparison_strictly_paired() -> None:
    """Use patient-specific median PID and require both D009 seeds."""
    data = pd.DataFrame(dict(
        patient=["child#002"] * 3, repeat=[0] * 3, rollout_id=[0, 1, 2],
        seed=[2, 4, 6], sensor_seed=[3, 5, 7], mean_risk=[1., 2., 3.],
        failure=[True, False, False], min_bg=[0., 80., 100.],
        pct_eu=[60.] * 3, pct_hypo=[10.] * 3, pct_hyper=[30.] * 3,
    ))
    pid = data.assign(mean_risk=[10., 2., 1.])
    row = compare(data, pid.iloc[::-1])
    assert row["median_risk"] == 2
    assert row["failure_rate"] == pytest.approx(100 / 3)
    assert row["pct_below_pid_median"] == pytest.approx(100 / 3)
    for wrong in (pid.iloc[:2], pd.concat([pid, pid]),
                  pid.assign(sensor_seed=[3, 4, 7])):
        with pytest.raises(ValueError):
            compare(data, wrong)
