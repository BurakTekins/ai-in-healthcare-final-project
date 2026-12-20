# T00 setup and integration inventory

## Verified environment

On 2026-12-18, the locked environment was installed on macOS arm64 with
Python 3.12.16 and project-local uv 0.14.0. `uv pip check` passed.
RL4BG is a separate, clean checkout at
`c9e2189d44566d195bacb2e2d3b6d3a9aed1faed`.
The existing setup tests passed: SAC and PID imports, an untrained two-layer
GRU policy forward pass, and one simulator step. This is a compatibility
check, not training or an experimental result.

No upstream changes or new dependencies were needed. The checks emit upstream
invalid-escape warnings and dependency deprecation warnings from
matplotlib/pyparsing and pkg_resources. Training updates, checkpoint loading
and long rollouts remain unverified.

## Upstream module map

Paths are relative to the pinned RL4BG checkout.

| Task | Existing implementation | Project work remaining |
| --- | --- | --- |
| T01 | `bgp/simglucose/envs/simglucose_gym_env.py`: `DeepSACT1DEnv` | Environment adapter, history layout and dose conversion (D003/D012). |
| T02 | `bgp/simglucose/simulation/scenario_gen.py`: `RandomBalancedScenario`, `harris_benedict` | Generator validation and adapter (D007). |
| T03 | `bgp/simglucose/analysis/risk.py`, `bgp/rl/reward_functions.py` | Risk and aggregation adapter (D011). |
| T04 | `bgp/simglucose/controller/basal_bolus_ctrller.py`: `ManualBBController`; `bgp/manual_bb.py` | Controller and reusable meal bolus adapter. |
| T05 | `bgp/rl/pid.py`: `PID` | Controller adapter, validation-only tuning and PID-MA. |
| T06 | `bgp/rl/rlkit_platform.py`: `simulate_policy` | Common evaluator, CSV output, full horizons and seed checks. |
| T07 | `bgp/rlkit/torch/sac/sac.py`, `bgp/rlkit/torch/sac/policies.py`, `bgp/rlkit/torch/networks.py`, `bgp/rlkit/data_management/` | SAC-GRU/replay adapters and training update validation. |
| T08 | `bgp/rl/rlkit_platform.py`: training and `get_best_itr`; `bgp/rlkit_run.py` | Training entry point, resume, selector records and project configuration without debug overrides. |
| T09 | T07/T08 components and `simulate_policy` | RL-Scratch experiment orchestration and evaluation. |
| T10 | SAC components and `ManualBBController` | Meal-announcement composition and experiments. |
| T11 | `bgp/rl/rlkit_platform.py` | Transfer orchestration, separate rewards and evaluation by epoch. |

The upstream launcher and `manual_bb.py` contain executable experiment code
and machine-specific settings. Read them as references; do not import or run
them for setup. Keep upstream intact and implement project adapters.

## Seed configuration follow-up

The T00 follow-up branch is `fix/t00-seed-config`; the original task branch
is `task/t00-setup`. `seed_block` now validates the `offsets` mapping against
both endpoints of the split ranges and rejects overlap before allocating
any seed block. Valid configurations retain the same block numbers.

The [decision-log status map](decisions.md#reading-the-t00-records) identifies
the current D009 mapping and explains which pending statements are historical.
Block allocation is implemented. Training reset integration and capacity
remain T06/T08 prerequisites, as already recorded; this follow-up does not
change those behaviors or claim new team acceptance.

## Pending acceptance

- A teammate must repeat README setup and smoke checks on another machine.
- The team must confirm shared interfaces before dependent work.
- Human decision ownership remains pending at the user's request.
- D009 block allocation and exhaustion checks are implemented in
  `config/seeds.yaml` and `src/seeds.py`. T06/T08 must integrate effective-seed
  checking before upstream resets and preserve counters when resuming.
- T08 timing determines feasible experiment scope; no runtime estimate is
  inferred from the single-step smoke check.
