"""Check T08 selection and the released training schedule."""

from pathlib import Path

import pytest

from src.training import Schedule, select_checkpoints


def _select(
    directory: Path, metrics: list[tuple[int, float, float, float, float]]
) -> dict:
    rows = []
    for index, (length, score, risk, minimum, maximum) in enumerate(metrics):
        (directory / f"itr_{index}.pt").touch()
        rows.append(dict(
            epoch=index + 1, validation_steps=length, mean_return=score,
            mean_risk=risk, min_bg=minimum, max_bg=maximum,
        ))
    return select_checkpoints(rows, directory)


def test_schedule_matches_d008() -> None:
    """Keep the full schedule independent of upstream debug overrides."""
    schedule = Schedule()
    assert schedule.epochs == 300
    assert schedule.training_steps == 5760
    assert schedule.validation_steps == 2880


def test_released_selection_and_strict_band_are_distinct(tmp_path: Path) -> None:
    """Prioritize length then floor and return, with no released ceiling."""
    result = _select(tmp_path, [
        (10, -1, 1, 29, 200),
        (9, 0, 6, 40, 190),
        (10, -2, 2, 35, 1001),
        (10, -4, 4, 30, 1000),
        (10, -8, 8, 40, 180),
    ])
    assert result["released"] == 3
    assert result["threshold"] == 30
    assert result["fallback"] is False
    assert result["minimum_risk"] == 1
    assert result["strict"] == 4
    assert result["final"] == 5


def test_fallback_uses_longest_runs_only(tmp_path: Path) -> None:
    """Accept the fallback threshold itself and report no strict winner."""
    result = _select(tmp_path, [
        (8, -1, 1, 29, 180),
        (10, -4, 4, 20, 180),
        (10, -2, 2, 18, 180),
        (10, -1, 1, 17, 180),
    ])
    assert result["fallback"] is True
    assert result["threshold"] == pytest.approx(18)
    assert result["released"] == 3
    assert result["strict"] is None
    assert result["minimum_risk"] == 1


def test_empty_history_cannot_select_a_model(tmp_path: Path) -> None:
    """Reject a run without validation data."""
    with pytest.raises(ValueError):
        select_checkpoints([], tmp_path)
