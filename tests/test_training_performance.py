"""Check T08 simulation and action collection against the original path."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from src.training import (
    Schedule,
    build_agent,
    cache_simulator_parameters,
    train_epoch,
)


@pytest.mark.parametrize("patient", ["child#001", "adolescent#002", "adult#001"])
def test_parameter_cache_preserves_simulation(patient: str) -> None:
    """Match all state variables, measurements and rewards across resets."""
    agent = build_agent(patient, 0, Schedule())
    reference = agent.training_env
    optimized = deepcopy(reference)
    cache_simulator_parameters(optimized)
    for _ in range(2):
        np.testing.assert_array_equal(reference.reset(), optimized.reset())
        for action in np.linspace(-0.1, 0.15, 30):
            obs, reward, done, _ = reference.step(action)
            actual, score, terminal, _ = optimized.step(action)
            assert score == reward
            assert terminal == done
            np.testing.assert_array_equal(actual, obs)
            np.testing.assert_array_equal(
                reference.env.patient.state, optimized.env.patient.state
            )
            assert reference.env.insulin_hist[-1] == optimized.env.insulin_hist[-1]


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_action_collection_preserves_online_updates(device: str) -> None:
    """Retain the released sampling, update order and trained weights."""
    schedule = Schedule(epochs=1, training_steps=4, validation_steps=2)
    reference = build_agent("adult#001", 0, schedule, device=device)
    obs = reference._start_new_rollout()
    for _ in range(schedule.training_steps):
        obs = reference._take_step_in_env(obs)
        reference._try_to_train()
    optimized = build_agent("adult#001", 0, schedule, device=device)
    row = train_epoch(optimized)
    assert row["updates"] == reference._n_train_steps_total == 1
    np.testing.assert_array_equal(
        optimized.replay_buffer._actions[:4],
        reference.replay_buffer._actions[:4],
    )
    for left, right in zip(reference.networks, optimized.networks, strict=True):
        torch.testing.assert_close(
            left.state_dict(), right.state_dict(), atol=0, rtol=0
        )
