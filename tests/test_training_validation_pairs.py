"""Check D009 validation pairs across T08 epochs and restarts."""

from pathlib import Path

import pytest

from src.checkpoints import restore_epochs, save_epoch
from src.seeds import seed_block
from src.training import Schedule, build_agent, train_epoch, validate


def test_validation_pairs_survive_restore(tmp_path: Path) -> None:
    """Check the actual simulator seeds before and after a two-epoch save."""
    schedule = Schedule(epochs=3, training_steps=2, validation_steps=3)
    agent = build_agent("adult#001", 0, schedule)
    block = seed_block("validation", "adult#001", 0)
    for epoch in (1, 2):
        row = dict(epoch=epoch, **train_epoch(agent), **validate(agent, epoch))
        save_epoch(agent, tmp_path, row, {})

    restored = build_agent("adult#001", 0, schedule)
    rows = restore_epochs(restored, tmp_path, {})
    rows.append(validate(restored, 3))
    pairs = [(r["validation_seed"], r["validation_sensor"]) for r in rows]
    assert pairs == [
        (block.seed_at(i), block.seed_at(i + 1)) for i in (1, 3, 5)
    ]


def test_validation_capacity_reserves_two_indices_per_epoch() -> None:
    """Reject the first schedule beyond the available validation pairs."""
    block = seed_block("validation", "adult#001", 0)
    capacity = (block.end - block.start) // 2
    with pytest.raises(ValueError, match="exhausted"):
        build_agent("adult#001", 0, Schedule(epochs=capacity + 1))


def test_restore_rejects_overlapping_validation_pairs(tmp_path: Path) -> None:
    """Reject a legacy stride-one row even if metadata is identical."""
    schedule = Schedule(epochs=2, training_steps=2, validation_steps=3)
    agent = build_agent("adult#001", 0, schedule)
    block = seed_block("validation", "adult#001", 0)
    for epoch in (1, 2):
        row = dict(epoch=epoch, **train_epoch(agent), **validate(agent, epoch))
        row.update(validation_seed=block.seed_at(epoch),
                   validation_sensor=block.seed_at(epoch + 1))
        save_epoch(agent, tmp_path, row, {})
    with pytest.raises(ValueError, match="validation"):
        restore_epochs(agent, tmp_path, {})
