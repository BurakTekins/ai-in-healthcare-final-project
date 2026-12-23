"""Verify the T10 recovery boundary without changing a live run."""

import json
from pathlib import Path

import pytest
import torch

from scripts import t10_recovery as recovery
from src import t10, training
from src.seeds import seed_block


PATIENT = "adolescent#002"


def test_disjoint_training_only_capacity() -> None:
    """Cover every possible reset, including the last sensor, per target."""
    blocks = []
    schedule = training.Schedule(epochs=100)
    for patient in recovery.ORDER:
        block = recovery.extension(patient, 0, schedule)
        assert block.start > 3_120_982
        assert block.seed_at(100 * 5761 + 1) <= block.end
        assert all(block.start > b.end or block.end < b.start for b in blocks)
        blocks.append(block)
    assert len(blocks) == 6
    for patient, repeat, epochs in (("child#001", 0, 100), (PATIENT, 1, 100),
                                    (PATIENT, 0, 300)):
        with pytest.raises(ValueError):
            recovery.extension(patient, repeat, training.Schedule(epochs=epochs))


def test_only_exact_training_exhaustion_triggers() -> None:
    """A poor validation score, CUDA error or validation exhaustion must stop."""
    valid = {"status": "failed", "error": "ValueError('Seed block exhausted: "
             "index 11111 exceeds the reserved interval [366663, 377773]')"}
    assert recovery.exhausted(PATIENT, valid)
    assert not recovery.exhausted("adult#003", valid)
    for other in (dict(valid, status="checkpoint", failure=True),
                  dict(valid, error="RuntimeError('CUDA error')"),
                  dict(valid, error=valid["error"].replace("366663", "1366663"))):
        assert not recovery.exhausted(PATIENT, other)


def test_queue_preserves_order_and_skips_completed() -> None:
    """Resume only a failed patient and the untouched suffix of the queue."""
    def row(index: int, status: str, suffix: str = "") -> dict:
        return dict(patient=recovery.ORDER[index], repeat="0", epochs="100",
                    run_id=f"ma_{index}{suffix}", status=status)

    log = [row(0, "started"), row(0, "completed"),
           row(1, "started"), row(1, "failed")]
    assert recovery.pending(log) == (1, "ma_1")
    log.extend([row(1, status, "_continued") for status in ("started", "completed")])
    assert recovery.pending(log) == (2, None)
    for bad in (row(2, "started"), row(3, "completed"),
                row(0, "completed"), dict(row(2, "completed"), epochs="300")):
        with pytest.raises(ValueError):
            recovery.pending(log + [bad])


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_continuation_restores_replay_and_preserves_parent(
    tmp_path: Path, device: str,
) -> None:
    """Replay a real short RL-MA prefix and resume twice across the boundary."""
    schedule = training.Schedule(epochs=3, training_steps=3, validation_steps=3)
    meta = dict(patient=PATIENT, method="rl_ma", repeat=0)
    parent, models = tmp_path / "original", tmp_path / "continued"
    parent.mkdir()
    agent = training.build_agent(PATIENT, 0, schedule, device)
    agent.training_env = t10.MealTrainingEnv(agent.training_env)
    first = dict(epoch=1, **training.train_epoch(agent), **t10.validate(agent, 1))
    recovery.save_epoch(agent, parent, first, meta)
    previous = (parent / "itr_0.pt").read_bytes()
    block = recovery.extension(PATIENT, 0, training.Schedule(epochs=100))
    next_agent = training.build_agent(PATIENT, 0, schedule, device)
    rows, extended = recovery.restore(next_agent, parent, models, meta, block)
    assert rows == [first]
    assert extended["continuation_of"] == parent.name
    assert next_agent.replay_buffer.num_steps_can_sample() == 3
    assert next_agent._n_train_steps_total == agent._n_train_steps_total
    for left, right in zip(agent.networks, next_agent.networks):
        torch.testing.assert_close(left.state_dict(), right.state_dict(), atol=0, rtol=0)
    second = dict(epoch=2, **training.train_epoch(next_agent),
                  **t10.validate(next_agent, 2))
    assert second["training_first_seed"] == block.start + 1
    assert second["validation_seed"] == seed_block("validation", PATIENT, 0).start + 3
    recovery.save_epoch(next_agent, models, second, extended)
    expected = training.train_epoch(next_agent)
    restart = training.build_agent(PATIENT, 0, schedule, device)
    history, saved = recovery.restore(restart, parent, models, meta, block)
    assert history == [first, second] and extended == saved
    assert isinstance(restart.training_env, t10.MealTrainingEnv)
    assert training.train_epoch(restart) == expected
    assert (parent / "itr_0.pt").read_bytes() == previous
    assert json.loads(json.dumps(extended)) == extended
