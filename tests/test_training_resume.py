"""Check the training reset seed boundary."""

import pytest

from src import training
from src.seeds import seed_block


def test_guard_reserves_sensor_before_training_reset() -> None:
    """Stop without advancing a seed when the sensor would cross a block."""
    block = seed_block("training", "child#001", 0)
    agent = training.build_agent("child#001", 0, training.Schedule())
    env = agent.training_env
    env.seeds = dict.fromkeys(env.seeds, block.end - 1)
    with pytest.raises(ValueError, match="exhausted"):
        env.reset()
    assert env.seeds["scenario"] == block.end - 1
