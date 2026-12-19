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

The complete suite passed with 67 tests on macOS arm64 in the locked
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
