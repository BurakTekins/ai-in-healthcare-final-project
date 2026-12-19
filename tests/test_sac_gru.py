"""Verify the released SAC-GRU wiring, the D003 dose scaling and T06 use."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from bgp.rl.reward_functions import magni_reward
from bgp.rlkit.data_management.env_replay_buffer import EnvReplayBuffer
from bgp.rlkit.torch.sac.policies import MakeDeterministic
from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv

from src.agents.replay_buffer import build_replay_buffer
from src.agents.sac_gru import (
    SACGRUController,
    _DeferredAdam,
    build_algorithm,
    build_networks,
)
from src.env import BGEnv
from src.seeds import seed_block


PATIENT = "adult#001"
TRAINING_BLOCK = seed_block("training", PATIENT, 0)
VALIDATION_BLOCK = seed_block("validation", PATIENT, 0)
TEST_SEED = seed_block("test", PATIENT, 0).seed_at(0)
OBSERVATION_SHAPE = (2, 48)
FLAT_OBSERVATION = 96
ACTION_DIM = 1

# Paper section 4 and bgp/rlkit_run.py.
HIDDEN_SIZE = 128
NUM_LAYERS = 2
LEARNING_RATE = 3e-4
BATCH_SIZE = 256
DISCOUNT = 0.99
SOFT_TARGET_TAU = 0.005
REPLAY_BUFFER_SIZE = 1000000
BASAL_SCALING = 43.2
SAMPLE_MINUTES = 5
VALIDATION_SEED_OFFSET = VALIDATION_BLOCK.start - TRAINING_BLOCK.start


def training_environment() -> DeepSACT1DEnv:
    """Build the launcher's scaled environment that drives SAC training."""
    return DeepSACT1DEnv(
        reward_fun=magni_reward,
        source_dir=str(Path(os.environ["RL4BG_ROOT"]).resolve()),
        patient_name=PATIENT,
        seeds=dict.fromkeys(("numpy", "sensor", "scenario"), TRAINING_BLOCK.seed_at(0)),
        update_seed_on_reset=True,
        termination_penalty=100_000,
        reset_lim={"lower_lim": 10, "upper_lim": 1000},
        n_hours=4,
        hist_init=True,
        bw_meals=True,
        harrison_benedict=True,
        meal_duration=SAMPLE_MINUTES,
        action_cap=None,
        action_scale="basal",
        action_bias=0,
        basal_scaling=BASAL_SCALING,
    )


@pytest.fixture
def networks() -> tuple:
    """Create the three released networks on the CPU."""
    torch.manual_seed(0)
    return build_networks(OBSERVATION_SHAPE, ACTION_DIM, "cpu")


@pytest.fixture
def simulator() -> BGEnv:
    """Provide one reset BGEnv on a test seed."""
    env = BGEnv(PATIENT, TEST_SEED, None)
    env.reset()
    return env


def test_networks_match_the_released_architecture(networks: tuple) -> None:
    """Use two GRU layers of hidden size 128 for the policy, Q and value."""
    policy, qf, vf = networks
    for network in (policy, qf, vf):
        assert isinstance(network.features, nn.GRU)
        assert network.features.hidden_size == HIDDEN_SIZE
        assert network.features.num_layers == NUM_LAYERS
        assert network.features.batch_first is True
    # The Q network appends the action as an extra input channel.
    assert qf.features.input_size == OBSERVATION_SHAPE[0] + 1
    assert policy.features.input_size == OBSERVATION_SHAPE[0]
    assert vf.features.input_size == OBSERVATION_SHAPE[0]
    assert policy.last_fc.out_features == ACTION_DIM
    assert policy.last_fc_log_std.out_features == ACTION_DIM
    assert qf.last_fc.out_features == 1
    assert vf.last_fc.out_features == 1


def test_network_forward_shapes_and_policy_squashing(networks: tuple) -> None:
    """Return one squashed action per observation in a batch."""
    policy, qf, vf = networks
    batch = 4
    obs = torch.rand(batch, FLAT_OBSERVATION) * 200.0
    action, mean, log_std, _, _, _, _, _ = policy(obs)
    assert action.shape == (batch, ACTION_DIM)
    assert mean.shape == (batch, ACTION_DIM)
    assert log_std.shape == (batch, ACTION_DIM)
    assert torch.all(action.abs() < 1.0)
    assert qf(obs, action).shape == (batch, 1)
    assert vf(obs).shape == (batch, 1)
    deterministic, *_ = policy(obs, deterministic=True)
    assert torch.allclose(deterministic, torch.tanh(mean))


def test_algorithm_uses_the_paper_hyperparameters() -> None:
    """Wire one Q network, a value network and the released optimizers."""
    torch.manual_seed(0)
    algorithm = build_algorithm(
        training_environment(),
        num_epochs=1,
        num_steps_per_epoch=BATCH_SIZE,
        num_steps_per_eval=BATCH_SIZE,
        validation_seed_offset=VALIDATION_SEED_OFFSET,
    )
    assert algorithm.discount == DISCOUNT
    assert algorithm.batch_size == BATCH_SIZE
    assert algorithm.replay_buffer_size == REPLAY_BUFFER_SIZE
    assert algorithm.soft_target_tau == SOFT_TARGET_TAU
    assert algorithm.reward_scale == 1
    assert algorithm.use_automatic_entropy_tuning is True
    assert algorithm.target_entropy == -ACTION_DIM
    assert isinstance(algorithm.qf_criterion, nn.SmoothL1Loss)
    assert isinstance(algorithm.vf_criterion, nn.SmoothL1Loss)
    # One Q network and one value network, plus the soft-updated target.
    assert len(algorithm.networks) == 4
    assert algorithm.target_vf is not algorithm.vf
    optimizers = (
        algorithm.policy_optimizer,
        algorithm.qf_optimizer,
        algorithm.vf_optimizer,
        algorithm.alpha_optimizer,
    )
    for optimizer in optimizers:
        assert isinstance(optimizer, torch.optim.Adam)
        for group in optimizer.param_groups:
            assert group["lr"] == pytest.approx(LEARNING_RATE)
            assert group["weight_decay"] == 0


def test_algorithm_rejects_an_environment_that_does_not_scale() -> None:
    """Refuse an environment that would leave or repeat the D003 scaling."""
    env = BGEnv(PATIENT, TEST_SEED, None)
    env.reset()
    assert env.upstream.action_scale != "basal"
    with pytest.raises(ValueError, match="action_scale"):
        build_algorithm(
            env.upstream,
            num_epochs=1,
            num_steps_per_epoch=BATCH_SIZE,
            num_steps_per_eval=BATCH_SIZE,
            validation_seed_offset=VALIDATION_SEED_OFFSET,
        )


def test_training_update_gives_finite_losses_on_simulator_data() -> None:
    """Run one SAC update on a batch of real simulated transitions."""
    torch.manual_seed(0)
    algorithm = build_algorithm(
        training_environment(),
        num_epochs=1,
        num_steps_per_epoch=BATCH_SIZE,
        num_steps_per_eval=BATCH_SIZE,
        validation_seed_offset=VALIDATION_SEED_OFFSET,
    )
    env = algorithm.training_env
    assert env is not algorithm.env
    assert VALIDATION_BLOCK.start <= algorithm.env.seeds["scenario"] <= VALIDATION_BLOCK.end
    obs = env.reset()
    for _ in range(BATCH_SIZE):
        assert TRAINING_BLOCK.start <= env.seeds["scenario"] <= TRAINING_BLOCK.end
        action, _ = algorithm.policy.get_action(obs)
        next_obs, reward, terminal, _ = env.step(action.item())
        algorithm.replay_buffer.add_sample(
            observation=obs,
            action=action,
            reward=reward,
            terminal=terminal,
            next_observation=next_obs,
        )
        obs = env.reset() if terminal else next_obs
    assert algorithm.replay_buffer.num_steps_can_sample() >= BATCH_SIZE

    algorithm.to("cpu")
    algorithm.need_to_update_eval_statistics = True
    algorithm._do_training()
    statistics = algorithm.eval_statistics
    for key in ("QF Loss", "VF Loss", "Policy Loss", "Alpha", "Alpha Loss"):
        assert np.isfinite(statistics[key]), key
    for network in algorithm.networks:
        for parameter in network.parameters():
            assert torch.isfinite(parameter).all()


def test_deferred_q_update_applies_the_gradient_recorded_at_step() -> None:
    """Match a plain Adam step taken where the released code steps."""
    torch.manual_seed(0)
    reference = nn.Linear(3, 1)
    deferred = nn.Linear(3, 1)
    deferred.load_state_dict(reference.state_dict())
    inputs = torch.rand(5, 3)

    plain = torch.optim.Adam(reference.parameters(), lr=LEARNING_RATE)
    plain.zero_grad()
    reference(inputs).sum().backward()
    plain.step()

    recorded = _DeferredAdam(deferred.parameters(), lr=LEARNING_RATE)
    recorded.zero_grad()
    deferred(inputs).sum().backward()
    before = [p.detach().clone() for p in deferred.parameters()]
    recorded.step()
    for parameter, original in zip(deferred.parameters(), before):
        assert torch.equal(parameter, original)
    # A later backward adds gradients the released order never applied here.
    deferred(inputs).mul(7.0).sum().backward()
    recorded.apply_recorded_update()

    for updated, expected in zip(deferred.parameters(), reference.parameters()):
        assert torch.allclose(updated, expected)


def test_replay_buffer_holds_the_released_capacity() -> None:
    """Size the buffer at one million transitions and sample batches."""
    env = training_environment()
    buffer = build_replay_buffer(env, REPLAY_BUFFER_SIZE)
    assert isinstance(buffer, EnvReplayBuffer)
    assert buffer._max_replay_buffer_size == REPLAY_BUFFER_SIZE
    assert buffer.num_steps_can_sample() == 0

    obs = env.reset()
    for _ in range(4):
        next_obs, reward, terminal, _ = env.step(0.0)
        buffer.add_sample(
            observation=obs,
            action=np.zeros(ACTION_DIM),
            reward=reward,
            terminal=terminal,
            next_observation=next_obs,
        )
        obs = next_obs
    assert buffer.num_steps_can_sample() == 4
    batch = buffer.random_batch(2)
    assert batch["observations"].shape == (2, FLAT_OBSERVATION)
    assert batch["actions"].shape == (2, ACTION_DIM)


@pytest.mark.parametrize("size", [0, -1, 2.5])
def test_replay_buffer_rejects_an_invalid_capacity(size: object) -> None:
    """Refuse a capacity that is not a positive whole number."""
    with pytest.raises(ValueError):
        build_replay_buffer(training_environment(), size)


def test_controller_scales_the_dose_exactly_once(simulator: BGEnv) -> None:
    """Match the released translate() rate at the five-minute boundary."""
    torch.manual_seed(0)
    policy, _, _ = build_networks(OBSERVATION_SHAPE, ACTION_DIM, "cpu")
    controller = SACGRUController(policy)
    obs, info = simulator.reset()
    controller.reset(info["patient_params"])

    with torch.no_grad():
        action, _ = policy.get_action(info["raw_obs"], deterministic=True)
    # The scaled training environment is the released reference; BGEnv
    # converts units without scaling, so it cannot serve as one.
    expected_rate = training_environment().translate(action.item())
    assert controller.act(obs, info) == pytest.approx(
        expected_rate * SAMPLE_MINUTES
    )


def test_controller_respects_the_universal_action_space(
    simulator: BGEnv,
) -> None:
    """Keep every dose inside the nonnegative range bounded by omega_b."""
    obs, info = simulator.reset()
    basal = info["patient_params"]["basal"]
    max_units = BASAL_SCALING * basal * SAMPLE_MINUTES
    rng = np.random.default_rng(0)
    for index in range(20):
        torch.manual_seed(index)
        policy, _, _ = build_networks(OBSERVATION_SHAPE, ACTION_DIM, "cpu")
        controller = SACGRUController(policy)
        controller.reset(info["patient_params"])
        noisy = dict(info)
        noisy["raw_obs"] = rng.uniform(0.0, 400.0, size=FLAT_OBSERVATION)
        dose = controller.act(obs, noisy)
        assert isinstance(dose, float)
        assert 0.0 <= dose <= max_units


def test_controller_maps_the_negative_range_to_no_insulin(
    simulator: BGEnv,
) -> None:
    """Deliver nothing when the squashed policy output is negative."""
    torch.manual_seed(0)
    policy, _, _ = build_networks(OBSERVATION_SHAPE, ACTION_DIM, "cpu")
    with torch.no_grad():
        policy.last_fc.weight.zero_()
        policy.last_fc.bias.fill_(-5.0)
    obs, info = simulator.reset()
    controller = SACGRUController(policy)
    controller.reset(info["patient_params"])
    assert controller.act(obs, info) == 0.0

    with torch.no_grad():
        policy.last_fc.bias.fill_(5.0)
    basal = info["patient_params"]["basal"]
    expected = BASAL_SCALING * basal * SAMPLE_MINUTES
    assert controller.act(obs, info) == pytest.approx(expected, rel=1e-3)


def test_controller_dose_passes_through_the_pump(simulator: BGEnv) -> None:
    """Let the pump discretize and bound the dose, as it does upstream."""
    torch.manual_seed(0)
    policy, _, _ = build_networks(OBSERVATION_SHAPE, ACTION_DIM, "cpu")
    controller = SACGRUController(policy)
    obs, info = simulator.reset()
    controller.reset(info["patient_params"])
    pump = simulator.upstream.env.pump

    dose = controller.act(obs, info)
    obs, _, _, _, info = simulator.step(dose)
    delivered = pump.bolus(dose / SAMPLE_MINUTES) * SAMPLE_MINUTES
    assert info["insulin"] == pytest.approx(delivered)

    # The released simulator routes the policy rate through the bolus channel.
    maximum = pump._params["max_bolus"]
    _, _, _, _, info = simulator.step(maximum * 10 * SAMPLE_MINUTES)
    assert info["insulin"] == pytest.approx(maximum * SAMPLE_MINUTES)


def test_controller_rejects_nan_action(simulator: BGEnv, networks: tuple) -> None:
    """Keep a numerical failure distinct from a valid zero dose."""
    policy, _, _ = networks
    obs, info = simulator.reset()
    controller = SACGRUController(policy)
    controller.reset(info["patient_params"])
    with torch.no_grad():
        policy.last_fc.bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        controller.act(obs, info)


def test_controller_is_deterministic_at_evaluation(simulator: BGEnv) -> None:
    """Return the mean action, so repeated evaluations agree."""
    torch.manual_seed(0)
    policy, _, _ = build_networks(OBSERVATION_SHAPE, ACTION_DIM, "cpu")
    controller = SACGRUController(policy)
    obs, info = simulator.reset()
    controller.reset(info["patient_params"])
    doses = {controller.act(obs, info) for _ in range(5)}
    assert len(doses) == 1

    sampled = set()
    for seed in range(5):
        torch.manual_seed(seed)
        action, _ = policy.get_action(info["raw_obs"], deterministic=False)
        sampled.add(action.item())
    assert len(sampled) > 1


def test_controller_accepts_a_released_deterministic_policy(
    simulator: BGEnv,
) -> None:
    """Unwrap the MakeDeterministic policy stored in a checkpoint."""
    torch.manual_seed(0)
    policy, _, _ = build_networks(OBSERVATION_SHAPE, ACTION_DIM, "cpu")
    obs, info = simulator.reset()
    plain = SACGRUController(policy)
    wrapped = SACGRUController(MakeDeterministic(policy))
    plain.reset(info["patient_params"])
    wrapped.reset(info["patient_params"])
    assert wrapped.act(obs, info) == pytest.approx(plain.act(obs, info))


def test_controller_requires_a_reset_before_acting(simulator: BGEnv) -> None:
    """Refuse to act before the patient's basal rate is known."""
    torch.manual_seed(0)
    policy, _, _ = build_networks(OBSERVATION_SHAPE, ACTION_DIM, "cpu")
    controller = SACGRUController(policy)
    obs, info = simulator.reset()
    with pytest.raises(RuntimeError):
        controller.act(obs, info)
    with pytest.raises(ValueError):
        controller.reset({"basal": 0.0})


def test_controller_runs_through_the_shared_environment(
    simulator: BGEnv,
) -> None:
    """Drive BGEnv for an hour, as the T06 harness will."""
    torch.manual_seed(0)
    policy, _, _ = build_networks(OBSERVATION_SHAPE, ACTION_DIM, "cpu")
    controller = SACGRUController(policy)
    obs, info = simulator.reset()
    controller.reset(info["patient_params"])
    for _ in range(12):
        dose = controller.act(obs, info)
        obs, reward, terminated, truncated, info = simulator.step(dose)
        assert obs.shape == (48, 2)
        assert np.isfinite(reward)
        assert not terminated and not truncated
