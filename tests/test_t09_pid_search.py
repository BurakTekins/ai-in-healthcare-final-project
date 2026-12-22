"""Check the T09 use of the D015 search and D011 scoring."""

import pytest

from scripts.t09_pid_search import best_candidate, simulate
from src.pid_tuning import validation_seeds


def test_median_and_stable_order() -> None:
    """Rank by median and preserve the earliest candidate on ties."""
    first = (-0.01, -0.001, -0.1)
    second = (-0.02, -0.001, -0.1)
    assert best_candidate([(first, [1, 2, 100]), (second, [3, 3, 3])]) == (first, 2)
    assert best_candidate([(first, [2, 1, 5]), (second, [2, 2, 2])]) == (first, 2)
    for bad in ([1, 2], [1, 2, float("nan")], [1, -1, 2]):
        with pytest.raises(ValueError):
            best_candidate([(first, bad)])


def test_t09_pid_validation_only() -> None:
    """Reject both test seeds and sensor seeds supplied as base seeds."""
    seed = validation_seeds("child#002", 0, 3)[0]
    for invalid in (seed + 1, 2033333):
        with pytest.raises(ValueError):
            simulate(("child#002", (-1e-5, -1e-7, -1e-4), invalid))


def test_t09_pid_retains_finite_undershoots() -> None:
    """Score the complete real validation case that previously failed."""
    patient = "child#002"
    seed = validation_seeds(patient, 0, 3)[0]
    row = simulate((patient, (-1e-5, -1e-7, -0.01), seed))
    assert row["steps"] == 2880
    assert row["seed"] == seed and row["sensor_seed"] == seed + 1
    assert row["negative_steps"] > 0 and row["min_bg"] < 0
    assert row["failure"] and row["mean_risk"] > 0
