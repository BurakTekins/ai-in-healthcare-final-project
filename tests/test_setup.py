"""CPU smoke checks for the pinned RL4BG checkout."""

import os
from pathlib import Path

import numpy as np
import torch


def test_replication_imports() -> None:
    """Load the upstream training components without running the launcher."""
    from bgp.rl.rlkit_platform import SoftActorCritic
    from bgp.rl.pid import PID

    assert callable(SoftActorCritic)
    assert callable(PID)


def test_simulator_policy_step() -> None:
    """Run one simulated transition using an untrained policy."""
    from bgp.rl.reward_functions import magni_reward
    from bgp.rlkit.torch.sac.policies import GRUTanhGaussianPolicy
    from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv

    torch.manual_seed(0)
    env = DeepSACT1DEnv(
        reward_fun=magni_reward,
        source_dir=str(Path(os.environ["RL4BG_ROOT"]).resolve()),
        patient_name="adult#001",
        seeds={"numpy": 0, "sensor": 0, "scenario": 0},
        n_hours=4,
        hist_init=True,
        bw_meals=True,
        harrison_benedict=True,
        meal_duration=5,
        action_cap=None,
        action_scale="basal",
        basal_scaling=43.2,
    )
    obs = env.reset()
    policy = GRUTanhGaussianPolicy(
        obs_dim=env.observation_space.shape,
        action_dim=1,
        device=os.environ["DEVICE"],
        hidden_size=128,
        num_layers=2,
    )
    with torch.no_grad():
        action, _ = policy.get_action(obs, deterministic=True)
    assert action.shape == (1,)
    assert np.isfinite(action).all()
    next_obs, reward, _, _ = env.step(action.item())
    assert next_obs.shape == obs.shape == (96,)
    assert np.isfinite(next_obs).all()
    assert np.isfinite(reward)
