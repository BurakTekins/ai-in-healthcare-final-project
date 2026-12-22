"""Check the T09 training-only extension and recovery boundary."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from scripts.t09_continue import extension_block, restore_continuation
from src.checkpoints import save_epoch
from src.seeds import SeedBlock, seed_block
from src.training import Schedule, build_agent, train_epoch, validate


PATIENT = "adolescent#002"


def test_extension_capacity_and_isolation() -> None:
    """Reserve even the final sensor in the all-terminal worst case."""
    schedule = Schedule(epochs=100)
    block = extension_block(PATIENT, 0, schedule, 79)
    assert block.start > 2_999_999
    assert block.seed_at(21 * (5760 + 1) + 1) <= block.end
    with pytest.raises(ValueError, match="exhausted"):
        block.seed_at(block.end - block.start + 1)
    for patient, repeat in (("adult#002", 0), (PATIENT, 1)):
        with pytest.raises(ValueError):
            extension_block(patient, repeat, schedule, 79)
    with pytest.raises(ValueError):
        extension_block(PATIENT, 0, replace(schedule, epochs=300), 79)
    with pytest.raises(ValueError):
        extension_block(PATIENT, 0, schedule, 78)


def test_recovery_preserves_state_and_restarts_after_extension(
    tmp_path: Path,
) -> None:
    """Verify the original state, then replay a supplemental epoch exactly."""
    schedule = Schedule(epochs=3, training_steps=3, validation_steps=3)
    parent, models = tmp_path / "parent", tmp_path / "continued"
    parent.mkdir()
    metadata = {"patient": PATIENT, "repeat": 0}
    block = SeedBlock(3_000_000, 3_000_020)
    agent = build_agent(PATIENT, 0, schedule)
    first = dict(epoch=1, **train_epoch(agent), **validate(agent, 1))
    save_epoch(agent, parent, first, metadata)
    original = (parent / "itr_0.pt").read_bytes()
    resume = build_agent(PATIENT, 0, schedule)
    rows, extended = restore_continuation(
        resume, parent, models, metadata, block, 1,
    )
    assert rows == [first]
    assert extended["extension"]["start"] == block.start
    assert resume._n_train_steps_total == agent._n_train_steps_total
    for left, right in zip(agent.networks, resume.networks, strict=True):
        torch.testing.assert_close(
            left.state_dict(), right.state_dict(), atol=0, rtol=0,
        )
    assert resume.replay_buffer.num_steps_can_sample() == 3
    second = dict(epoch=2, **train_epoch(resume), **validate(resume, 2))
    assert second["training_first_seed"] == block.start + 1
    assert second["validation_seed"] == seed_block("validation", PATIENT, 0).start + 3
    save_epoch(resume, models, second, extended)
    expected = train_epoch(resume)
    restarted = build_agent(PATIENT, 0, schedule)
    rows, again = restore_continuation(
        restarted, parent, models, metadata, block, 1,
    )
    assert rows == [first, second]
    assert again == extended
    assert train_epoch(restarted) == expected
    assert (parent / "itr_0.pt").read_bytes() == original
    with pytest.raises(ValueError):
        restore_continuation(
            restarted, parent, models, metadata, SeedBlock(3_100_000, 3_100_020), 1,
        )
    with pytest.raises(ValueError):
        restore_continuation(
            restarted, parent, tmp_path / "wrong", {"repeat": 2}, block, 1,
        )
