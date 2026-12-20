"""Compare full SAC updates with immediate and deferred Q steps on CPU."""

import numpy as np
import torch

from bgp.rlkit.torch.sac.sac import SoftActorCritic
from src.agents.sac_gru import SACGRU, build_algorithm
from test_sac_gru import (
    BATCH_SIZE,
    LEARNING_RATE,
    TRAINING_BLOCK,
    VALIDATION_SEED_OFFSET,
    training_environment,
)


def _agent() -> SACGRU:
    torch.manual_seed(TRAINING_BLOCK.start)
    agent = build_algorithm(
        training_environment(),
        num_epochs=1,
        num_steps_per_epoch=BATCH_SIZE,
        num_steps_per_eval=BATCH_SIZE,
        validation_seed_offset=VALIDATION_SEED_OFFSET,
    )
    agent.to("cpu")
    return agent


def _snapshot(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().clone()


def _unpack(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def test_full_sac_updates_match_saved_forward_values() -> None:
    """Keep forward values intact while vanilla Adam steps in upstream order."""
    deferred = _agent()
    reference = _agent()
    reference.qf_optimizer = torch.optim.Adam(
        reference.qf.parameters(), lr=LEARNING_RATE
    )
    env = deferred.training_env
    obs = env.reset()
    for _ in range(BATCH_SIZE):
        action, _ = deferred.policy.get_action(obs)
        next_obs, reward, done, _ = env.step(action.item())
        for agent in (deferred, reference):
            agent.replay_buffer.add_sample(
                observation=obs, action=action, reward=reward,
                terminal=done, next_observation=next_obs,
            )
        obs = env.reset() if done else next_obs

    for _ in range(2):
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        deferred.need_to_update_eval_statistics = True
        deferred._do_training()

        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        reference.need_to_update_eval_statistics = True
        with torch.autograd.graph.saved_tensors_hooks(_snapshot, _unpack):
            SoftActorCritic._do_training(reference)

        for key in ("QF Loss", "VF Loss", "Policy Loss", "Alpha Loss"):
            assert np.isfinite(reference.eval_statistics[key])
            assert deferred.eval_statistics[key] == reference.eval_statistics[key]
        assert torch.equal(deferred.log_alpha, reference.log_alpha)
        for actual, expected in zip(
            deferred.networks, reference.networks, strict=True
        ):
            torch.testing.assert_close(
                actual.state_dict(), expected.state_dict(), rtol=0, atol=0
            )
        for actual, expected in zip(
            deferred.policy.parameters(), reference.policy.parameters(),
            strict=True,
        ):
            assert torch.equal(actual.grad, expected.grad)
        for name in (
            "policy_optimizer", "qf_optimizer", "vf_optimizer", "alpha_optimizer"
        ):
            torch.testing.assert_close(
                getattr(deferred, name).state_dict()["state"],
                getattr(reference, name).state_dict()["state"],
                rtol=0, atol=0,
            )
