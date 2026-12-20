"""Check single-action transfers against the pinned policy and controller."""

import numpy as np
import pytest
import torch

from src.agents.sac_gru import SACGRUController
from src.training import Schedule, build_agent, RolloutPolicy


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_rollout_action_and_random_sequence(device: str) -> None:
    """Return fresh, identical actions without changing the next RNG draw."""
    agent = build_agent("adult#001", 0, Schedule(), device=device)
    policy = agent.policy
    fast = RolloutPolicy(policy)
    fast.reset()
    fast.set_num_steps_total(0)
    obs = agent._start_new_rollout()
    observations = [obs, obs * 0.95, obs * 1.05]
    torch.manual_seed(43)
    expected = [policy.get_action(x)[0] for x in observations]
    next_draw = torch.rand(4, device=device)
    torch.manual_seed(43)
    actual = [fast.get_action(x)[0] for x in observations]
    np.testing.assert_array_equal(actual, expected)
    assert torch.equal(torch.rand(4, device=device), next_draw)
    reference = SACGRUController(policy)
    controller = SACGRUController(fast)
    for item in (reference, controller):
        item.reset({"basal": agent.training_env.ideal_basal})
    for raw in observations:
        info = {"raw_obs": raw}
        assert controller.act(obs, info) == reference.act(obs, info)
