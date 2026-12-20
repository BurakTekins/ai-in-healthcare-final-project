"""Released SAC-GRU agent and the controller that evaluates it in BGEnv."""

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from torch import nn

from bgp.rlkit.torch.networks import SimpleGRUQ
from bgp.rlkit.torch.sac.policies import (
    GRUTanhGaussianPolicy,
    MakeDeterministic,
)
from bgp.rlkit.torch.sac.sac import SoftActorCritic
from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv

from src.agents.replay_buffer import build_replay_buffer
from src.env import CONFIG_PATH as ENV_CONFIG_PATH


CONFIG_PATH = Path(__file__).resolve().parents[2] / "config/agent.yaml"
LOSS_FUNCTIONS = {"huber": nn.SmoothL1Loss, "mse": nn.MSELoss}


def agent_settings() -> dict[str, Any]:
    """Load the approved SAC-GRU hyperparameters."""
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _dose_settings() -> tuple[float, int]:
    """Return the shared basal scaling and sampling interval (D003)."""
    with ENV_CONFIG_PATH.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    return float(settings["basal_scaling"]), int(settings["sample_minutes"])


def build_networks(
    observation_shape: Sequence[int], action_dim: int, device: str = "cpu"
) -> tuple[GRUTanhGaussianPolicy, SimpleGRUQ, SimpleGRUQ]:
    """Create the policy, Q and value networks wired in rlkit_platform."""
    channels, length = (int(value) for value in observation_shape)
    if channels < 1 or length < 1 or action_dim < 1:
        raise ValueError(
            "Observation shape and action dimension must be positive"
        )
    network = agent_settings()["network"]
    options = {
        "device": device,
        "hidden_size": network["hidden_size"],
        "num_layers": network["num_layers"],
        "dilation": network["dilation"],
    }
    policy = GRUTanhGaussianPolicy(
        obs_dim=[channels, length], action_dim=action_dim, **options
    )
    # The Q network reads the action as an extra input channel.
    qf = SimpleGRUQ(
        input_size=[channels + 1, length], output_size=1, **options
    )
    vf = SimpleGRUQ(input_size=[channels, length], output_size=1, **options)
    return policy, qf, vf


class _DeferredAdam(torch.optim.Adam):
    """Adam that records an update and applies it on request.

    Delay the Q update until policy backpropagation has finished reading
    the parameters used in the forward pass.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Start with no recorded update."""
        super().__init__(*args, **kwargs)
        self._recorded: list[torch.Tensor | None] = []

    def _parameters(self) -> list[torch.Tensor]:
        """List every parameter this optimizer owns, in a stable order."""
        return [
            parameter
            for group in self.param_groups
            for parameter in group["params"]
        ]

    def step(self, closure: Any = None) -> None:
        """Record the gradients the released code would have applied here."""
        self._recorded = [
            None if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in self._parameters()
        ]

    def apply_recorded_update(self) -> None:
        """Restore the recorded gradients and run the real Adam update."""
        if not self._recorded:
            return
        for parameter, gradient in zip(self._parameters(), self._recorded):
            parameter.grad = gradient
        self._recorded = []
        super().step()


class SACGRU(SoftActorCritic):
    """Released Soft Actor-Critic adapted to the project's library versions."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Defer the Q update without changing its learning rate or decay."""
        super().__init__(*args, **kwargs)
        group = self.qf_optimizer.param_groups[0]
        self.qf_optimizer = _DeferredAdam(
            self.qf.parameters(),
            lr=group["lr"],
            weight_decay=group["weight_decay"],
        )

    def _do_training(self) -> None:
        """Run the released update, then apply the deferred Q update."""
        super()._do_training()
        self.qf_optimizer.apply_recorded_update()

    def get_batch(self) -> dict[str, torch.Tensor]:
        """Convert a replay batch without the removed `np.bool` alias.

        The upstream helper names an alias that NumPy dropped in 1.24. Its
        branch only recast boolean arrays, and the released buffer stores
        floats and `uint8` flags, so float tensors reproduce its result.
        """
        batch = self.replay_buffer.random_batch(self.batch_size)
        return {
            key: torch.from_numpy(value).float().to(self.device)
            for key, value in batch.items()
            if value.dtype != np.dtype("O")
        }


def build_algorithm(
    env: DeepSACT1DEnv,
    *,
    num_epochs: int,
    num_steps_per_epoch: int,
    num_steps_per_eval: int,
    validation_seed_offset: int,
    device: str = "cpu",
) -> SACGRU:
    """Wire the released Soft Actor-Critic for a scaled training environment.

    The environment applies the universal action scaling, so the policy output
    must reach it unscaled. Callers move the result onto the device and train.
    """
    basal_scaling, _ = _dose_settings()
    if env.action_scale != "basal":
        raise ValueError(
            "Training needs action_scale='basal' so the environment applies "
            f"the D003 scaling exactly once, not {env.action_scale!r}"
        )
    if env.action_bias != 0:
        raise ValueError(
            f"The released action bias is 0, not {env.action_bias}"
        )
    if env.basal_scaling != basal_scaling:
        raise ValueError(
            f"Basal scaling {env.basal_scaling} disagrees with the approved "
            f"{basal_scaling} in config/env.yaml"
        )
    settings = agent_settings()
    optimizer = settings["optimizer"]
    training = settings["training"]
    loss_name = optimizer["loss_function"]
    if loss_name not in LOSS_FUNCTIONS:
        raise ValueError(f"Unknown loss function: {loss_name}")
    buffer_size = settings["replay_buffer_size"]
    policy, qf, vf = build_networks(
        env.observation_space.shape,
        int(np.prod(env.action_space.shape)),
        device,
    )
    learning_rate = float(optimizer["learning_rate"])
    return SACGRU(
        env=env,
        policy=policy,
        qf=qf,
        vf=vf,
        loss_criterion=LOSS_FUNCTIONS[loss_name],
        replay_buffer=build_replay_buffer(env, buffer_size),
        replay_buffer_size=buffer_size,
        policy_lr=learning_rate,
        qf_lr=learning_rate,
        vf_lr=learning_rate,
        weight_decay=optimizer["weight_decay"],
        gradient_max_value=optimizer["gradient_max_value"],
        batch_size=training["batch_size"],
        discount=training["discount"],
        reward_scale=training["reward_scale"],
        soft_target_tau=training["soft_target_tau"],
        use_automatic_entropy_tuning=training["automatic_entropy_tuning"],
        num_epochs=num_epochs,
        num_steps_per_epoch=num_steps_per_epoch,
        num_steps_per_eval=num_steps_per_eval,
        max_path_length=num_steps_per_epoch,
        validation_seed_offset=validation_seed_offset,
        save_environment=True,
        device=device,
    )


class SACGRUController:
    """Convert the deterministic policy output into a five-minute dose."""

    def __init__(
        self, policy: GRUTanhGaussianPolicy | MakeDeterministic
    ) -> None:
        """Accept a trained policy, or the deterministic checkpoint wrapper."""
        self.policy = getattr(policy, "stochastic_policy", policy)
        self._basal_scaling, self._sample_minutes = _dose_settings()
        self._max_units: float | None = None

    def reset(self, patient_params: Mapping[str, Any]) -> None:
        """Set the patient's upper dose bound from the ideal basal rate."""
        basal = float(patient_params["basal"])
        if not math.isfinite(basal) or basal <= 0:
            raise ValueError("The basal rate must be finite and positive")
        self._max_units = basal * self._basal_scaling * self._sample_minutes

    def act(
        self, obs: NDArray[np.float64], info: Mapping[str, Any]
    ) -> float:
        """Return the mean action as insulin units for one five-minute step."""
        if self._max_units is None:
            raise RuntimeError("Call reset before asking for a dose")
        # The released networks read the upstream channel-major history.
        raw = np.asarray(info["raw_obs"], dtype=np.float64)
        self.policy.eval()
        with torch.no_grad():
            action, _ = self.policy.get_action(raw, deterministic=True)
        value = float(action.item())
        if not math.isfinite(value):
            raise ValueError("The policy action must be finite")
        # The negative half of the squashed range means no insulin (D003).
        return max(0.0, value) * self._max_units
