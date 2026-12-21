# T07 SAC-GRU agent

## Use

`src/agents/sac_gru.py` wires the released Soft Actor-Critic, GRU policy and
GRU critics. Hyperparameters live in `config/agent.yaml`; the epoch lengths
stay with T08 because D008 owns the training schedule.

```python
from src.agents.sac_gru import SACGRUController, build_algorithm, build_networks

policy, qf, vf = build_networks((2, 48), action_dim=1)
algorithm = build_algorithm(
    training_env,                       # scaled upstream environment
    num_epochs=300,
    num_steps_per_epoch=5760,
    num_steps_per_eval=2880,
    validation_seed_offset=1000000,
)
algorithm.to("cpu")                     # the caller moves and trains
```

RL4BG copies the supplied environment into `algorithm.training_env` and
adds the validation seed offset to the original object (`algorithm.env`).
Collect training transitions from `algorithm.training_env` only. T08 must
check effective seeds against D009 on initialization and every reset.

`build_networks` creates two GRU layers of hidden size 128 for all three
networks. The Q network reads the action as a third input channel, as
`SimpleGRUQ` expects. `build_algorithm` adds automatic entropy tuning, the
Huber criterion, Adam at 3e-4, batch 256, gamma 0.99 and a buffer of 1e6
transitions from `src/agents/replay_buffer.py`.

## Where the dose is scaled

The paper's universal action space maps the squashed policy output to
`omega_b = 43.2 x basal rate`, and its negative half means no insulin. D003
requires this to happen exactly once. There are two paths and each scales in
a different place:

| Path | Who scales | Why |
| --- | --- | --- |
| Training | The upstream environment, with `action_scale='basal'` | The released training loop steps the environment with the raw policy output |
| Evaluation through `BGEnv` | `SACGRUController` | `BGEnv` uses `action_scale=1` and only converts units to a rate |

`build_algorithm` rejects a training environment that does not use
`action_scale='basal'`, bias 0 and the approved 43.2, so the scaling cannot
go missing or be applied twice.

`SACGRUController` follows the T00 contract. `reset(patient_params)` reads
the ideal basal rate and fixes the upper bound; `act(obs, info)` reads the
upstream channel-major history from `info['raw_obs']`, takes the mean action
and returns insulin units for one five-minute step:

```
units = max(0, tanh(mean)) * basal * 43.2 * 5
```

This equals the released `translate()` rate times the sampling interval, so a
dose sent back through `BGEnv.step` reaches the pump exactly as it would
during training. The pump still discretizes and bounds delivery upstream.

The controller also accepts the `MakeDeterministic` wrapper stored in
released checkpoints, so T06 and T08 can pass either object.

## Deviations from the released code

Both adapters live in `SACGRU`, a subclass in `src/agents/sac_gru.py`.
The upstream checkout is unchanged.

**Batch conversion.** `bgp/rlkit/torch/torch_rl_algorithm.py` names `np.bool`,
which NumPy removed in 1.24. Its branch only recast boolean arrays, and the
released buffer stores float64 observations, rewards and actions with
`uint8` terminal flags, so no array ever took that branch. `SACGRU.get_batch`
builds the same float tensors without the removed name.

**Deferred Q update.** To avoid a Torch 2.5.1 version-counter error,
`_DeferredAdam` saves the Q gradients at the released optimizer step and
applies them after policy backpropagation. Tests verify that the parameters
stay unchanged until then and match a plain Adam step afterwards. Full SAC
update equivalence to Torch 1.3.1 remains unverified.

See the T07 entry in [decisions.md](decisions.md).

## Checks

`tests/test_sac_gru.py` covers the architecture, the released
hyperparameters, the scaling guard, dose bounds, pump discretization and
limits, deterministic evaluation, the deferred update and one SAC update on
real simulated transitions.

```sh
uv run --locked --env-file .env python -m pytest -q tests/test_sac_gru.py tests/test_sac_update.py tests/test_t07_pilot.py
```

`tests/test_sac_update.py` compares two consecutive full updates on CPU.
The reference calls the pinned SAC update with ordinary Adam and copies the
tensors saved for backward so the immediate Q step cannot change them.
Both paths use identical initial weights, simulator transitions, sampled
indices and policy randomness. The test requires exact equality of losses,
policy gradients, network states, entropy temperature and optimizer states.
This checks the forward-value assumption on Torch 2.5.1. It does not
establish which values Torch 1.3.1 actually used.

## Adult pilot

With permission for a long CPU run, use the following command.

```sh
uv run --locked --env-file .env python -m scripts.t07_pilot
```

`config/t07_pilot.yaml` fixes the pilot to adult#001, repeat 0, three
epochs. The script reuses the released online step and update methods.
The first 5,760 transitions fill the initial replay sample pool. The first
update occurs at step 5,760. Subsequent steps each trigger one update.
Validation uses the deterministic controller and the full 2,880 steps at
epoch 0 and after each epoch, using stride 1 for the base seed within
the D009 validation block.
The primary comparison is final mean Magni risk versus epoch 0. Differences
include variation in meals and sensor noise. One run cannot isolate the
effect of learning.

Each attempt gets a new directory under `results/t07_pilot/` containing
metadata, status and validation rows. This pilot does not select or retain
models for T09. T08 owns checkpoint selection and resume support.

### Observed pilot result

The recorded pilot used stride 1. Epochs 0 and 1 used (base, sensor)
pairs (1666660, 1666661) and (1666661, 1666662). Each sensor seed became
the next epoch's base seed. Sensor seeds themselves differed across
epochs. This overlap limits comparisons with independent stride-2
validation runs. The pilot script retains the original mapping for
reproduction.

The [validation rows](../results/t07_pilot/20261219T175511510410Z/validation.csv)
and [run metadata](../results/t07_pilot/20261219T175511510410Z/metadata.json)
record 17,280 training steps and 11,521 updates in 3,505.661 seconds,
including validation. Mean Magni risk was 116.93 before training and 108.30,
102.54 and 104.90 after each epoch. The final value was 10.29% below the
initial value, meeting the directional T07 check in this run. Risk increased
from epoch 2 to 3. Time above 180 mg/dL was still 97.22% at epoch 3.
These are validation measurements for one simulated adult, outside the
six-target comparison. No test scenarios were used for the pilot.
