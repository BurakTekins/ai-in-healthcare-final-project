"""Compare optimized online SAC gradients with the standard T07 update."""

import pytest
import torch

from src.training import (
    Schedule,
    build_agent,
    policy_action_gradients,
    train_epoch,
)


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_policy_gradient_and_critic_updates_match(device: str) -> None:
    """Compare repeated updates beyond the first statistics batch."""
    schedule = Schedule(epochs=2, training_steps=4, validation_steps=2)
    reference = build_agent("adult#001", 0, schedule, device=device)
    reference.exploration_policy = reference.policy
    reference.target_vf.requires_grad_(True)
    for _ in range(2):
        reference.need_to_update_eval_statistics = True
        obs = reference._start_new_rollout()
        for _ in range(schedule.training_steps):
            with torch.no_grad():
                obs = reference._take_step_in_env(obs)
            reference._try_to_train()

    agent = build_agent("adult#001", 0, schedule, device=device)
    for _ in range(2):
        train_epoch(agent)
    assert agent._n_train_steps_total == reference._n_train_steps_total == 5
    for param, expected in zip(
        agent.policy.parameters(), reference.policy.parameters(), strict=True
    ):
        assert torch.equal(param.grad, expected.grad)
    for actual, expected in zip(agent.networks, reference.networks, strict=True):
        torch.testing.assert_close(
            actual.state_dict(), expected.state_dict(), atol=0, rtol=0
        )
    for name in ("qf_optimizer", "policy_optimizer", "vf_optimizer",
                 "alpha_optimizer"):
        torch.testing.assert_close(
            getattr(agent, name).state_dict()["state"],
            getattr(reference, name).state_dict()["state"], atol=0, rtol=0,
        )
    assert all(param.requires_grad for param in agent.qf.parameters())


def test_critic_recovers_after_forward_error() -> None:
    """Keep critic parameters trainable even if policy evaluation fails."""
    agent = build_agent("adult#001", 0, Schedule())
    agent.need_to_update_eval_statistics = False
    action = torch.ones(1, 1, requires_grad=True)
    with policy_action_gradients(agent):
        with pytest.raises(RuntimeError):
            agent.qf(torch.zeros(1, 3), action)
        assert all(p.requires_grad for p in agent.qf.parameters())
    assert all(p.requires_grad for p in agent.qf.parameters())
