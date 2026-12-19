"""Check the adult pilot schedule, seed guards and simulator integration."""

import numpy as np
import pytest

from scripts.t07_pilot import build_pilot, validate
from src.seeds import seed_block


def test_pilot_uses_released_schedule_and_bounded_resets() -> None:
    """Include the sensor increment when checking automatic training resets."""
    agent = build_pilot()
    training = seed_block("training", "adult#001", 0)
    validation = seed_block("validation", "adult#001", 0)
    assert agent.num_epochs == 3
    assert agent.num_env_steps_per_epoch == 5760
    assert agent.min_num_steps_before_training == 5760
    assert agent.num_steps_per_eval == 2880
    assert agent.env.seeds["scenario"] == validation.start
    env = agent.training_env
    assert env.termination_penalty == 100_000
    obs = agent._start_new_rollout()
    assert env.seeds["scenario"] == training.seed_at(1)
    assert env.env.sensor.seed == training.seed_at(2)
    agent._take_step_in_env(obs)
    agent._try_to_train()
    assert agent.replay_buffer.num_steps_can_sample() == 1
    assert agent._n_train_steps_total == 0
    env.seeds = dict.fromkeys(env.seeds, training.end - 1)
    with pytest.raises(ValueError, match="exhausted"):
        env.reset()
    assert env.seeds["scenario"] == training.end - 1


def test_pilot_validation_uses_only_validation_data() -> None:
    """A short integration check must leave the training buffer untouched."""
    agent = build_pilot()
    block = seed_block("validation", "adult#001", 0)
    row = validate(agent, epoch=0, steps=12)
    assert row["validation_seed"] == block.start
    assert row["sensor_seed"] == block.start + 1
    assert row["steps"] == 12
    assert np.isfinite(row["mean_risk"])
    assert row["mean_return"] == pytest.approx(-row["mean_risk"])
    assert agent.replay_buffer.num_steps_can_sample() == 0
    with pytest.raises(ValueError, match="exhausted"):
        validate(agent, epoch=block.end - block.start, steps=1)
