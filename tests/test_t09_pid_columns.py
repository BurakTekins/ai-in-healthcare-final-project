"""Check CSV field positions across the two D011 scoring paths."""

from scripts.t09_pid_search import score_readings


def test_pid_validation_fields_have_one_order() -> None:
    """A negative glucose value must not move the risk or failure column."""
    positive = score_readings([100.0, 140.0])
    negative = score_readings([-0.01, 140.0])
    assert list(positive) == list(negative)
    assert negative["min_bg"] == -0.01
    assert negative["failure"] and negative["negative_steps"] == 1
    assert negative["mean_risk"] > positive["mean_risk"]
