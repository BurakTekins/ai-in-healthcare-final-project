"""Validate the T10 PID-MA reference against the original T05 rollout."""

from pathlib import Path

import pytest

from scripts import t10_pid_ma as ma
from src.pid_tuning import _validation_rollout, validation_seeds


def test_identity_and_validation_seeds() -> None:
    """Require PID-MA on a D010 target and validation-only pairs."""
    patient = "adult#002"
    seed = validation_seeds(patient, 0, 3)[0]
    gains = (-0.00001, -0.0000001, -0.0001)
    for other, base in ((patient, seed + 1), (patient, seed + 1000000),
                        ("adult#001", seed)):
        with pytest.raises(ValueError):
            ma.rollout((other, gains, base, 1))
    actual = ma.rollout((patient, gains, seed, 1))
    reference = _validation_rollout("pid_ma", patient, 0, gains, seed, 1)
    for key, value in reference.items():
        if key != "seconds":
            assert actual[key] == pytest.approx(value)
    assert ma.TABLE.name == "pid_ma_gains.csv"
    assert len(ma.TARGETS) == 6


def test_medical_failure_retained_and_pairing_required() -> None:
    """Keep failed scenarios in the three-rollout median."""
    rows = [dict(seed=i, sensor_seed=i + 1, mean_risk=v, failure=v > 50)
            for i, v in zip([2, 4, 6], [1.0, 3.0, 200.0])]
    assert ma.score(rows, [2, 4, 6]) == 3
    for invalid in (rows[:2], rows[::-1], rows + [rows[0]],
                    [dict(rows[0], sensor_seed=4), *rows[1:]],
                    [dict(rows[0], mean_risk=float("nan")), *rows[1:]]):
        with pytest.raises(ValueError):
            ma.score(invalid, [2, 4, 6])
