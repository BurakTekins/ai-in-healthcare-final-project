"""Replay buffer for the released SAC-GRU agent."""

from bgp.rlkit.data_management.env_replay_buffer import EnvReplayBuffer
from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv


def build_replay_buffer(env: DeepSACT1DEnv, size: int) -> EnvReplayBuffer:
    """Reserve a flat transition buffer shaped by the environment spaces."""
    if type(size) is not int or size <= 0:
        raise ValueError("Replay buffer size must be a positive integer")
    return EnvReplayBuffer(size, env)
