# T01 simulator adapter

## Contract and units

`src/env.py` implements the existing BGEnv constructor and reset/step
contract. `config/env.yaml` holds the released settings and D012 rewards.
The adapter uses the unchanged pinned DeepSACT1DEnv, CGM, pump, patient
tables and history initialization. All 30 patients are covered by tests.

`step(insulin_units)` accepts a nonnegative finite dose over five minutes.
It divides by five and calls upstream with `action_scale=1` and no action
bias or extra action cap. The released pump still quantizes and caps the
rate. The observation reshapes the original channel-major history to
`(48, 2)` and converts the insulin column from U/min to U. Initialization
values come from the released patient history, not zeros or mock data.

`info['raw_obs']` is a separate copy of the original 96-value observation
with insulin rates intact. Released policies must use this history and
their action conversion must produce a physical dose before calling the
adapter. The adapter does not reapply the policy's basal scaling.

`oracle_state=True` returns the current 13-dimensional patient state instead
of history; the raw policy history remains in info. Info also contains BG,
CGM, simulation time, delivered insulin in U, consumed carbohydrates in g,
effective seeds, and a copy of patient parameters. Basal uses U/min; TDI
uses U/day; body_weight uses kg; age_group is child, adolescent or adult.
CR and CF are also retained from Quest2.csv for baseline adapters.

BG means the released five-minute average of true glucose. Preserve that
raw sample for termination/failure checks; do not replace it with CGM or
the logarithm clamp used inside the Magni risk function.

## Rewards and horizons

Call `set_reward_mode` before or after reset:

| Mode | Reward | Terminal flag |
| --- | --- | --- |
| training (default) | Negative Magni risk, minus 100,000 when terminal | BG below 10 or above 1,000 mg/dL |
| evaluation | Negative Magni risk | Same flag; continue the full external horizon |
| transfer | Negative Magni risk plus 100, without penalty | Same flag; caller controls training resets |

The environment never automatically resets or truncates a trajectory.
An evaluation loop can continue stepping after termination, as in D012.
The evaluation harness must implement the agreed horizon, for example
2,880 steps over ten days. Training code must handle terminal resets.

## Seeds and supplied meal plans

`reset()` recreates the same episode from the constructor seed. Construct a
new environment with a new allocated seed when a new episode is required.
The upstream reset increments the sensor seed by one; info reports that
effective value. T06/T08 must check both base and base + 1 against their
assigned seed block and retain allocation state on resume. This adapter
does not allocate new repeats or silently consume new seed blocks.

This is a hard prerequisite for T08 integration, not an automatic fresh
episode API. The pinned rlkit training loop calls reset at epoch starts
and after terminal transitions. Connecting it unchanged to this adapter
would replay the same seeded episode. Before training starts, the T08
integration must connect each new episode to an allocated seed, check all
effective seeds against its block, and persist its counters on resume.
The selected integration must preserve the frozen deterministic-reset tests.
The follow-up does not select a new training reset policy or establish that
11,111 seeds suffice for every unstable training run. These remain explicit
integration/capacity prerequisites rather than completed training checks.

`meal_generator=None` retains the released stochastic generator, using
Harris-Benedict meals and the released five-minute duration. T02's validation
and adapter remain separate work.

A supplied bundled Scenario is copied, seeded and reset. The caller's plan
is unchanged. As explicitly approved by the user, queries are aligned by
elapsed time from the plan's start to the initialized episode's start.
The simulator patient state, history and clock are preserved. This also
handles CustomScenario plans with relative times or explicit datetimes.

With `announce_meals=True`, info reports grams scheduled for the next five
minute updates, allowing a controller to act before those meals. Previewing
uses a copy and cannot advance the actual plan. With announcements disabled,
the field is zero. `carbs` always reports consumption during the last step;
it must not be used as a future meal announcement.

## Executed checks

The initial T01 suite passed with 67 tests on macOS arm64 in the locked
Python 3.12 environment. Tests include all patients, comparison with an
unscaled upstream transition, dose/history conversions, repeated seeds,
different sensor noise and meal schedules, supplied-plan alignment, oracle
state, terminal rewards, continued evaluation and invalid-input rejection.
The pinned upstream working tree remained clean. Existing tests were not
modified. Upstream/dependency deprecation and invalid-escape warnings remain.

The no-meal adult#001 sanity run used 288 steps per condition and seed
2,000,000, with effective sensor seed 2,000,001. This is a functional smoke
check, not a model evaluation or full replication experiment; it does not
use a trained policy. Its provenance is in `results/t01_sanity.json`.

| Condition | Initial BG | Minimum BG | Maximum BG | Final BG |
| --- | --- | --- | --- | --- |
| Zero insulin | 106.83 | 89.80 | 358.34 | 358.34 |
| Basal only | 106.83 | 87.37 | 136.80 | 136.80 |

Values are mg/dL. Basal delivery was requested at 0.10561 U per step.
The basal trace stayed in 70–180 mg/dL over this day. The zero-insulin
trace became very high, without reaching the 1,000 mg/dL terminal bound.
The separate excessive-dose test reached the below-10 terminal bound.

![No-meal simulator sanity trajectories](../figures/t01_glucose_sanity.png)

The script preserves prior outputs and records code revision, dirty-tree
status, code/configuration hashes, upstream revision, environment, settings
and seeds. No RL training or full experiments were run for T01.

## Validation follow-up

`fix/t01-env-validation` adds setup diagnostics and upper-boundary tests.
A missing or whitespace-only `RL4BG_ROOT` now raises `RuntimeError` with
the `.env` loading command and a README setup reference. A nonexistent path,
a file instead of a directory, or a directory without the bundled patient
table raises `FileNotFoundError` with checkout guidance. This validates the
common path mistakes; pinned revision and full environment verification
still follow README setup.

The original zero-insulin criterion explicitly permits glucose to stay
very high instead of requiring a crossing above 1,000 mg/dL. The saved
24-hour sanity trace reaches 358.34 mg/dL. Its duration, results and the
documented criterion are preserved; no horizon was extended to force an
expected outcome.

Separate unit checks supply synthetic minute BG readings of 999, 1,000
and 1,001 mg/dL through the released aggregation, termination and reward
logic. They verify the strict above-1,000 condition, training penalty,
evaluation continuation and transfer reward. These synthetic inputs are
test fixtures, not simulated experimental results or evidence that the
zero-insulin patient trajectory crosses the threshold.

On this follow-up branch, the complete suite passed with 138 tests,
including 16 new setup/boundary cases. The existing T01 tests, saved sanity
outputs and pinned upstream checkout were unchanged. `git diff --check`
passed. No training or extended physiological rollout was run for this fix.
