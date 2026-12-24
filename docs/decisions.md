# Technical and scientific decisions

Use approved decisions for implementation. Before writing a dependent test, resolve any pending question with the team. Record the date, owner, options, rationale, evidence and deviations. Preserve superseded decisions by ID. Human owners have not yet been assigned.

## Reading the T00 records

D-numbered entries identify scientific decisions. Dated capacity reviews,
adapter notes and evidence sections record implementation history; they do
not independently approve new scientific behavior. Earlier text is retained
to preserve that history. Use the following status map for D009:

| Record | Current interpretation |
| --- | --- |
| [D009 seed allocation](#d009--seed-allocation) | Approved split ranges and separation requirements. |
| [D009 capacity review](#d009-capacity-review--2026-12-19) | Historical assessment of the 10,000-seed proposal. Its pending-allocation statement was superseded by the bounded allocation below. The training-capacity concern remains applicable. |
| [D009 bounded allocation](#d009-bounded-allocation--2026-12-19) | Current implemented mapping: 11,111 seeds per patient/repeat/split, with explicit exhaustion errors. |

The mapping is implemented; integration with training resets and worst-case
capacity are separate issues. This correction does not assign decision
owners, change reset behavior or assert that T00 team acceptance is complete.

## D001 — Reuse the authors' implementation

Approved 2026-12-18 · T00–T11

Use [RL4BG at c9e2189](https://github.com/MLD3/RL4BG/tree/c9e2189d44566d195bacb2e2d3b6d3a9aed1faed) directly to replicate [Fox et al.](https://proceedings.mlr.press/v126/fox20a/fox20a.pdf). Reuse preserves implementation details that an independent rewrite might miss. Keep the checkout unchanged, cite it, and document adapters. Preserve the replication results before the separate T16 extension. Report both outcomes even if neither improves on the comparator.

## D002 — Environment and simulator

Approved approach 2026-12-18 · T00, T01

Use uv and rebuild the dependency list around the imported modules. The original environment includes NumPy 1.18.1 and PyTorch 1.3.1 and failed dependency preparation on Python 3.12. Use the project's [uv manifest](../pyproject.toml) and [lockfile](../uv.lock) and Python 3.12 CPU setup as the initial compatibility target. Use the bundled `bgp/simglucose` simulator and `bgp/rlkit`. A standalone PyPI simulator may differ. Validate any change against the pinned source before running experiments.

## Implementation details from D001

Recorded 2026-12-18. Paths below refer to the pinned checkout. These are simulator settings for this course project.

| ID | Tasks | Behavior and evidence |
| --- | --- | --- |
| D003 | T01, T07 | The RL launcher uses basal scaling 43.2 and bias 0. The environment scales once and the pump bounds delivery. Preserve the U/min rate internally. Convert once at the project's five-minute dose boundary. See `bgp/rlkit_run.py`, `bgp/simglucose/envs/simglucose_gym_env.py` and `bgp/simglucose/actuator/pump.py`. |
| D004 | T04, T10 | Use the 140 mg/dL target, patient CR and CF from Quest2.csv and the 180-minute cooldown in `bgp/manual_bb.py`. Preserve the controller's correction logic. |
| D005 | T05 | In `bgp/rl/pid.py`, error is setpoint minus CGM. The integral accumulates error and the derivative uses signed error differences. Both integral and previous error start at zero. Preserve gain signs. The paper summary alone does not specify this implementation accurately. |
| D008 | T08 | Use 5,760 training steps and 2,880 validation steps per epoch. Count steps across training resets. Disable debug overrides in `bgp/rlkit_run.py`. |

## D011 — Risk and aggregation

Approved 2026-12-18 · T01, T03, T06, T08, T12

Use c0 = 3.5506 from `bgp/simglucose/analysis/risk.py` and `bgp/rl/reward_functions.py` for consistency with the released implementation. The paper prints 3.35506 on page 6. Report this discrepancy. Clamp BG to at least 1 for the logarithm only. Preserve raw BG for failures. Follow page 10 for risk aggregation. Compute the arithmetic mean of step risks within each ten-day rollout, then report the median and IQR across rollout means. Do not include reward penalties in this metric.

## D012 — Training and test horizons

Recorded 2026-12-18 · T01, T06, T08, T11

The environment flags BG below 10 or above 1,000 mg/dL. Standard training subtracts 100,000 from the terminal reward and resets. The test loop in `bgp/rl/rlkit_platform.py` calls step for the entire horizon without breaking on that flag. Preserve the full test trajectory and classify failure using raw minimum BG below 5 mg/dL. Keep transfer reward adjustments separate.

## D006 — Checkpoint selection

Approved 2026-12-18 · T08, T09

Use the released `get_best_itr` in `bgp/rl/rlkit_platform.py` as the primary selector. Keep the longest validation runs, then require minimum BG of at least 30 mg/dL. If none qualify, use 90% of the highest observed minimum among those runs. Maximize mean validation return among the survivors. Record the effective threshold and whether fallback occurred. This preserves the released behavior, which differs from the paper's strict 30–1,000 mg/dL description. Retain the paper comparison in E4.

## D007 — Meal generator

Approved 2026-12-18 · T02

Keep the bundled `harris_benedict` function in `bgp/simglucose/simulation/scenario_gen.py` unchanged for comparability. It uses weight bands for children and adolescents and assumes age 45 and height 177 cm for adults. Disclose the paper's reported age issue. Whether the released code reproduces that exact error remains unverified.

## D009 — Seed allocation

Approved 2026-12-18 · T00, T06, T08–T11, T16

Reserve inclusive ranges 0–999,999 for training, 1,000,000–1,999,999 for validation and 2,000,000–2,999,999 for testing. Preserve the launcher offsets. Allocate disjoint blocks for independent repeats and patients, accounting for resets and rollout indices. Adjacent base seeds plus a rollout index can otherwise reuse scenarios. Record the mapping in `config/seeds.yaml`. Pair test scenarios across methods and the extension for each patient and repeat. Start with one training seed and use three if compute permits.

## D010 — Core patients and transfer sources

Approved 2026-12-18 · T00, T09–T11, T12, T16

| Group | RL-Scratch transfer source | Comparison targets |
| --- | --- | --- |
| Child | child#001 | child#002, child#003 |
| Adolescent | adolescent#001 | adolescent#002, adolescent#003 |
| Adult | adult#001 | adult#002, adult#003 |

Train RL-Scratch on all nine. Use each source only for transfer within its age group and exclude sources from the six-target comparison. This keeps transfer sources distinct from targets and includes the difficult adolescent#002 case. Evaluate BB, PID and PID-MA on all 30 patients. Compare RL-Scratch, RL-MA and RL-Trans on the six targets. Use the same six targets for the RL-Scratch extension.

## D013 — Increase meal carbohydrates by 20% at evaluation

Approved 2026-12-18 · T16 · Owner Arda · Tested by Emirhan Kara

This replaces the earlier D013 proposal on missed meal announcements. We chose a single input change so the team can measure how a trained policy responds to higher carbohydrate intake without retraining.

For each of the six D010 targets, evaluate the same frozen T09 RL-Scratch checkpoint under two conditions. Use the original meal schedule as the baseline. In the second condition, multiply the carbohydrate grams of each generated meal or snack by 1.20 exactly once before the simulator consumes it. A 50 g meal becomes 60 g. Keep skipped meals absent.

Pair runs by patient, checkpoint and test seed. Keep meal times, sensor noise seeds, initial conditions and rollout duration identical. Do not change training, validation, model weights or controller settings. Store the new results separately.

Report mean glucose (mg/dL), time in range (70–180 mg/dL), time above range (>180 mg/dL) and mean Magni risk per rollout (D011). Calculate changes as increased minus baseline. Express changes in time percentages in percentage points.

## T00 compatibility and pending coordination — 2026-12-18

The [T00 inventory](t00_setup.md) maps pinned upstream modules to T01–T11.
The locked macOS arm64 environment passed the existing import and single-step
policy/simulator checks without upstream modifications or dependency changes.
These checks do not establish training or experiment correctness.

Human owner assignments are deferred at the user's request. Outstanding
coordination includes D007's published age discrepancy, D009's concrete block
mapping, T08 compute scope, shared-interface acceptance, and an independent
machine setup check. Scientific behavior remains governed by the existing
decisions; no formulas or hyperparameters were changed.

## D009 capacity review — 2026-12-19

The user authorized 10,000-seed blocks conditional on their suitability.
Source inspection does not establish sufficient training capacity, so this
proposal has not been adopted and `config/seeds.yaml` remains pending.

In the pinned `bgp/simglucose/envs/simglucose_gym_env.py`, `_reset` increments
all three seeds by one when `update_seed_on_reset` is enabled. In
`bgp/rlkit/core/rl_algorithm.py`, training resets at each epoch and after
terminal transitions. D008 requires 300 x 5,760 = 1,728,000 training steps.
A 10,000-seed block has no demonstrated capacity for all resets in an
unstable run; the source does not enforce a reset count below that limit.
This is a capacity concern, not an observed training result.

The proposed 30 patients x 3 repeats x 10,000 = 900,000 allocation fits each
million-seed split arithmetically, but that alone does not prevent a run
from crossing its block. The T06/T08 adapters must validate effective seeds
including initialization resets, rollout indices, epoch resets and resume
state. Any adopted finite allocation needs a boundary check that reports
exhaustion before another block is used. Do not wrap seeds, spill into the
next block or silently alter the training protocol. A complete training
allocation policy remains unresolved; increasing block size alone cannot
guarantee worst-case capacity within D009's fixed ranges.

## D009 bounded allocation — 2026-12-19

Authorized by the user to select and implement a suitable allocation. This
resolves the block mapping left pending in the earlier T00 notes; the
capacity concern recorded above remains a limitation of finite allocation.

Use the largest equal blocks that fit the approved split ranges:
floor(1,000,000 / (30 patients x 3 repeats)) = 11,111 seeds per block.
The 90 blocks consume 999,990 seeds per split; leave the last 10 unassigned.
This maximizes equal per-run capacity without changing D009's split bounds.
It does not guarantee that every unstable training run can finish within
its block. Do not change training length or reset behavior to fit a block.

`config/seeds.yaml` records patient group order (child, adolescent, adult),
10 patients per group, three repeats, and block size. Number patients within
each group from #001 to #010 and repeats from 0 to 2. Let patient_index be
zero-based in that order. The slot is patient_index x 3 + repeat. The block
starts at split_start + slot x 11,111 and ends at start + 11,110, inclusive.
Validation/test blocks retain the launcher's +1,000,000/+2,000,000 offsets.

Examples:

| Patient | Repeat | Training interval | Test interval |
| --- | --- | --- | --- |
| child#001 | 0 | 0–11,110 | 2,000,000–2,011,110 |
| child#001 | 1 | 11,111–22,221 | 2,011,111–2,022,221 |
| child#002 | 0 | 33,333–44,443 | 2,033,333–2,044,443 |
| adult#010 | 2 | 988,879–999,989 | 2,988,879–2,999,989 |

`src/seeds.py` provides `seed_block` and `SeedBlock.seed_at`. The latter
rejects negative/noninteger indices and raises an explicit exhaustion error
before a requested effective seed crosses the interval. T06/T08 must use it
for the complete effective index, including any increment during upstream
initialization, reset, epoch change or rollout. In particular, allocating
base + rollout and then allowing uncounted automatic resets is not safe.
Persist the effective counters and allocation configuration with checkpoints
and restore them on resume. Stop with an explicit error on exhaustion,
retain the run, and obtain a revised allocation decision before continuing.
Never wrap, spill into adjacent blocks or silently reuse seeds.

Pair test runs across methods, checkpoint-selection comparisons and T16
using the same effective index within the same patient/repeat block. Methods
may deliberately share those scenarios; independent repeats and patients
must not share blocks. The helper does not modify upstream or automatically
guard its internal reset calls; that integration belongs to T06/T08.

Unit checks cover all 270 split/patient/repeat intervals, launcher offsets,
determinism, invalid inputs, 100 distinct rollout indices and exhaustion.
No training was run to infer capacity.

## T01 adapter details — 2026-12-19

The shared constructor and reset/step signatures are preserved. Reuse
`DeepSACT1DEnv` with the released four-hour initialized history, CGM, pump,
five-minute steps, and Magni reward. The adapter accepts insulin doses in U
and divides by five before calling the unscaled upstream action interface.
Convert the insulin history back to U for `(48, 2)` observations. Retain the
unchanged channel-major rate history in `info['raw_obs']` for released policy
inference; T07 is responsible for converting its action to a physical dose
before passing it to this adapter. Do not apply basal scaling twice.

`set_reward_mode` selects D012 behavior: training (default) subtracts 100,000
on a terminal transition; evaluation uses negative Magni risk only; transfer
adds 100 and has no termination penalty. All modes report the upstream
10/1,000 limits but allow further steps without automatic reset. The caller
owns horizons and training resets. `info['bg']` is the unmodified released
five-minute BG sample, not CGM or a logarithm-clamped value.

A reset reconstructs the same seeded episode, preserving the released
history initialization. To vary episodes, construct an environment with a
new allocated seed. The bundled simulator increments the sensor seed once
inside its reset even with `update_seed_on_reset=False`; effective seeds are
reported in info. T06/T08 must validate both the supplied seed and the
reported sensor seed (base + 1) against their assigned block. There is no
additional hidden adapter seed increment.

`meal_generator=None` uses the released RandomBalancedScenario pending T02
validation. A supplied bundled Scenario is copied and reseeded so the caller's
object is unchanged. On 2026-12-19 the user explicitly approved interpreting
supplied plans relative to the initialized episode start: their first meal
must not disappear into the released history-initialization day. A project
scenario adapter translates queries by elapsed time while preserving the
simulator clock, patient state and history. Native bundled scenarios used via
None retain their original timing. Relative alignment is an adapter behavior,
not a change to the upstream generator or approved meal distributions.

Announcements report the carbohydrate grams scheduled for the next five
one-minute simulator updates. Query a copy to avoid advancing a stochastic
plan during announcement. `info['carbs']` reports grams actually consumed in
the preceding step, and `info['insulin']` reports the delivered dose after
pump quantization and limits. Basal patient parameters use U/min; TDI uses
U/day and body weight uses kg, taken from the pinned patient tables.

## D014 — Meal generator validation and low variability — 2026-12-19

Approved by the T02 owner · T02, S3

**Daily carbohydrate criterion.** `TASKS.md` requires mean daily carbohydrates
within 5% of a hand calculation but does not say how to treat skipped meals.
Compare with the sum of occurrence probability times mean slot size, including
the 1.2 factor that Algorithm 1 applies to meal sizes. This is the expected
value of the quantity being simulated. Two other readings were considered for
adult#001, where the generator averages 246.2 g: all six slots eaten (277.4 g)
and the paper's ExpectedCarbs before the 1.2 factor (231.2 g). The generator is
11.3% below the first and 6.5% above the second, so neither meets 5%. The
paper says occurrence and size were set to match the BMR-derived estimate;
report the 6.5% difference from that statement.

**Low variability.** Reuse the bundled SemiRandomBalancedScenario with
Harris-Benedict amounts: breakfast, lunch and dinner always occur with constant
sizes, and the timing standard deviation is configurable. This is close to the
paper's Figure 4b setup. The alternative, six slots with a smaller timing
deviation, needs custom generation code. The bundled scenario uses different
windows (5–10, 10–16, 16–22 h) and mean times (7.5, 13, 19 h) from Algorithm 1.
S3 must therefore compare timing deviations within this scenario, not against
the six-slot generator.

No upstream formula, distribution or parameter was changed. See the
[T02 notes](t02_meals.md) for the comparison with Algorithm 1.

## D011 coefficient evidence — 2026-12-19

Recorded during T03. No change to the approved D011 decision.

The paper prints c0 = 3.35506 on page 6 and states that the coefficients are
set such that risk(70) = risk(280) = 25. The released c0 = 3.5506 reproduces
those anchor points, giving 25.005 and 24.994. The printed value would give
about 22.33 at both points, roughly 10.7% lower, and scales the whole curve by
(3.35506 / 3.5506)^2 = 0.893. The printed coefficient is therefore most likely
a typographical error, which supports using the released value for both reward
and evaluation. Report the discrepancy in the final comparison.

The released `magni_risk_index` scores only the last element of its argument,
so `src/metrics.py` calls it once per reading rather than passing a trajectory.

## T07 library-version adapters — 2026-12-19

Recorded during T07 under D001 and D002. Both adapters live in
`SACGRU` in `src/agents/sac_gru.py`. The pinned checkout and the released
hyperparameters are unchanged.

`bgp/rlkit/torch/torch_rl_algorithm.py` reads `np.bool`, removed in NumPy
1.24. The branch it guards only recast boolean arrays, and the released
buffer stores float64 observations, actions and rewards with `uint8`
terminal flags, so the branch was never taken. `get_batch` produces the same
float tensors without the removed name.

The released `_do_training` steps the Q optimizer before policy
backpropagation. Torch 2.5.1 raises a version-counter error because the
policy loss depends on Q parameters modified by that step. The adapter
records the Q gradients at the original step and applies them after policy
backpropagation. The test checks the deferred Adam step against an immediate
Adam step using the same gradients. Numerical equivalence of the full SAC
update to Torch 1.3.1 remains unverified.

## T07 dose scaling boundary — 2026-12-19

Recorded during T07 under D003. The universal action space is applied exactly
once on each path. Training keeps the released behavior: the environment uses
`action_scale='basal'` with bias 0 and scaling 43.2, and the training loop
steps it with the raw squashed output. Evaluation through `BGEnv` cannot use
that path because `BGEnv` sets `action_scale=1` and only converts units to a
rate, so `SACGRUController` applies the scaling instead and returns
`max(0, tanh(mean)) * basal * 43.2 * 5` insulin units per five-minute step.
This equals the released `translate()` rate times the sampling interval.
`build_algorithm` refuses a training environment that is not scaled, so the
factor cannot be dropped or applied twice.

## T07 compatibility evidence and adult pilot — 2026-12-19

On Torch 2.5.1 CPU, two consecutive deferred SAC updates matched the
released update with ordinary Adam and saved forward tensor copies exactly
for the quantities checked in `tests/test_sac_update.py`. The copies are
used only in the reference test. Historical Torch 1.3.1 behavior remains
unverified.

The authorized T07 pilot used three D008 epochs on adult#001, repeat 0.
Epoch 0 denotes the untrained policy. Each validation used a fresh D009
seed and a fixed ten-day horizon, including after a training termination
flag. The comparison uses the final epoch to avoid selecting the lowest
observed risk. See [the T07 notes](t07_agent.md) for results and limitations.
This check leaves the T08 checkpoint protocol and T09 schedule unchanged.
## T01 validation follow-up — 2026-12-19

Implementation and verification under `fix/t01-env-validation`. Missing or
blank `RL4BG_ROOT` now produces actionable `.env`/README guidance, and an
invalid checkout path is rejected before upstream initialization.

Upper-boundary unit tests exercise the approved D012 behavior with synthetic
minute samples at 999, 1,000 and 1,001 mg/dL. They check terminal flags and
all three reward modes through released aggregation logic. This is functional
boundary verification, not a physiological rollout. The saved one-day
zero-insulin trajectory is preserved. TASKS.md already allows glucose to
stay very high instead of crossing 1,000; no criterion or experimental
horizon was changed to obtain a preferred outcome.

The review's reset finding is confirmed by the existing reproducibility
tests: resetting one object recreates the same episode. That behavior is
preserved. T08 must not connect rlkit epoch/terminal resets directly without
an episode-to-seed integration. Connecting fresh allocated episodes, guarding
effective seeds, preserving resume counters and resolving finite block
capacity remain prerequisites before training. This follow-up does not
claim to complete T08, change D009 or adopt a new training reset policy.
## T00 configuration consistency checks — 2026-12-19

Implementation correction under `fix/t00-seed-config`; no scientific
allocation or numerical setting changed. `src/seeds.py` now reads and
validates the `offsets` mapping before returning any block, including a
training block. Both validation and test offsets must be positive integers
and must translate both training interval endpoints to their declared split
endpoints. Missing, malformed or inconsistent offsets raise `ValueError`.
Consistent translations that create overlapping split intervals are also
rejected. The existing 11,111-seed allocation and exhaustion behavior remain
in force. New tests exercise invalid temporary configurations while leaving
all previously written tests unchanged.

## T04 basal-bolus adapter — 2026-12-20

Recorded during T04 under D001 and D004. The pinned checkout, the released
correction and cooldown logic and all approved parameters are unchanged.
`src/controllers/basal_bolus.py` constructs the released
`ManualBBController` with the `bgp/manual_bb.py` arguments: target 140,
low limit 140, 180-minute cooldown, `use_cf`, `use_bol` and `corrected`
enabled, `CR` and `CF` from `Quest2.csv` and `basal = BW * u2ss / 6000`,
all read from the shared `patient_params`.

**Carbohydrate estimation error and missed meals are disabled.** As approved
by the T04 owner, the adapter announces exact carbohydrates. The released
`bgp/manual_bb.py` script perturbs announced carbohydrates with a relative
normal error of standard deviation 0.2 and drops 5% of meals, but the
controller itself contains neither; both are properties of that script's
driver loop. The paper's policy in section 3.4.1 has no estimation error,
and the RL launcher `bgp/rlkit_run.py` sets `carb_error_std = 0` and
`carb_miss_prob = 0`. Keeping them disabled also makes BB, PID-MA and RL-MA
share one announcement model, so the meal-announcement comparison is
like-for-like. This removes a source of hypoglycemia and of carbohydrate
under-dosing present in the released BB script, which makes our BB baseline
more favorable than that script; report this with the results. A sensitivity
check that re-enables both would be a separate task.

**Announcement timing.** The released script boluses using the
carbohydrates consumed during the previous step, so its bolus lands five
minutes after the meal starts. The adapter instead reads
`info['meal_carbs_announced']` for the step about to be taken, which doses
simultaneously with the carbohydrate input as in the paper's `π(st)`, and
which is what the project's shared interface provides this field for. T01
documents that `info['carbs']` must not be used as an announcement.

**Nonnegative dose.** The released low-limit term can make the total
negative; upstream relies on the pump clamping it to `min_bolus`, which is 0
for the Insulet parameters in use. The adapter clamps the total at zero
because the shared contract requires a nonnegative dose and `BGEnv.step`
rejects negatives. Delivered insulin is therefore unchanged. The reusable
`meal_bolus` keeps the signed value so T05 and T10 can add it to their own
action before clamping.

The environment's `residual_bolus` branch is a second released
implementation of the same bolus with different cooldown handling. T04 does
not use it; T10 must record which one it uses.

No experiment was run for this task. The acceptance criteria in TASKS.md
require the full 30-patient protocol through T06 and remain unevaluated.

## D015 — PID tuning and controller consistency — 2026-12-20

Approved by the T05 owner before dependent tests and implementation · T05.
Preserve D005's released signed-error PID, cumulative error, previous-error
initialization and negative gains. Use a 140 mg/dL setpoint and each patient's
basal rate for both tuning and evaluation, for PID and PID-MA. The released
`bgp/pid_tester.py` instead tunes at 120 without a basal term, while
`bgp/pid_data_collection.py` evaluates at 140 with basal. The consistent
configuration here follows the latter and is a documented deviation from
that tuning script, not an exact reproduction of its tuning behavior.
PID-MA adds the unchanged signed T04 meal bolus to the signed PID dose and
clamps the combined dose once at zero; do not add T04 basal a second time.
Both controllers consume CGM and return five-minute doses at the D003
boundary. T04's exact announcements and cooldown behavior are retained.

Keep the released initial grids: kp = [-1e-5, -1e-4, -1e-3],
ki = [-1e-7, -1e-6, -1e-5], kd = [-1e-4, -1e-3, -1e-2]. Keep three search
rounds, three validation rollouts and ten days per rollout. Select by median
rollout-mean Magni risk, as required by T05/D011; the released tuning script
selects the mean instead. Reuse the same validation scenarios across all
candidates and rounds. Never select candidates using test seeds or results.

The pinned tuning script calls `update_grid_dict`, but that function is
absent from the pinned checkout. The owner approved an explicit replacement:
after each round, use five logarithmically spaced negative gains around the
best-so-far gain on each axis. The first refinement spans a factor of ten on
either side; subsequent refinement halves the log10 half-width. This keeps
negative signs, includes the center and narrows the range without importing
or running the executable upstream tuner. Stable ties keep the first
candidate encountered. This replacement is an approved methodological
completion, not a recovered implementation of the missing helper.

The owner authorized code and small smoke checks, but explicitly deferred
the full search. The full 30-patient PID/PID-MA evaluation still depends on
T06. No tuned gains or replication outcome can be claimed before those runs.

Validation seeds use disjoint pairs within the assigned validation block:
base = block.start + 2 x rollout_id, with sensor seed base + 1 checked before
simulation. The same pairs are deliberately reused across candidates,
rounds and the two methods for matched comparisons. A fresh BGEnv and a
fresh/reset controller are used for each rollout, and all ten days are
scored without stopping on the training terminal flag. No reward penalties
enter the mean Magni risk. This implements the existing D009/D011/D012
requirements for T05 and does not resolve RL-training reset capacity in T08.

## T06 evaluation I/O and interoperability — 2026-12-20

Implementation record under D009, D011 and D012; no scientific formula,
threshold, model hyperparameter or full evaluation budget changed.
The CLI's `--seed` identifies repeat 0, 1 or 2. Each rollout uses a fresh
environment/controller and the matching patient's test block, allocating
base + sensor pairs with stride two as in the T05 validation implementation.
Both seeds are checked before simulation and effective initialization seeds
must match. Methods share patient/repeat/rollout scenarios. Training and
validation seed ranges are not used for test rollouts.

Every requested step is evaluated despite training terminal flags; only
post-step true BG enters the existing T03 metric functions. Raw CSVs record
actual delivered insulin and consumed carbohydrates, not requested doses
or future meal announcements. BB and PID-MA enable exact announcements;
non-announcement methods do not. The evaluation reward mode removes training
penalties and transfer bias without changing risk calculations.

Summary rows are sorted by rollout ID. Reproducible metric files exclude
wall-clock data; per-rollout runtime is recorded separately in timings.csv.
Spawned CPU workers use a configured local thread count, with independent
simulators and controller state. Partial trajectories and errors are retained;
failed evaluations do not publish a successful complete summary. Existing
result directories and failed rollout sidecars prevent overwrite.

PID inputs must be frozen T05 selections with declared validation seeds,
matching target and an unambiguous source run. No published-gain fallback
or additional tuning is performed on evaluation results. Checkpoint loading
is tested against the released CPU snapshot's eval_policy/policy keys and
strict policy state dictionaries using the T07 architecture and mean action.
An evaluation-local byte-verified checkpoint copy freezes all worker inputs.
Raw trajectories and checkpoint copies stay in the existing ignored rollouts
directory; source checkpoint files are never modified by the harness.

T08 is not present in this checkout. Loading a real T08 output remains an
integration check once that task supplies its artifact. Supporting released
snapshots does not imply every future T08 format is already verified.
The full 30-patient BB protocol and its runtime were not run in T06 setup;
the retained two-rollout, one-day BB check is explicitly a functional smoke
check, not a replication experiment or a full-scale compute estimate.

## T08 integration and timing scope — 2026-12-20

T08 follows D008 with 5,760 online training steps and 2,880 validation
steps per epoch. The pinned `bgp/rlkit/samplers/util.py` rollout stops
at a terminal transition. For validation the project instead completes
the approved horizon as in T07. Only training uses the D012 penalty and
automatic terminal resets. All validation lengths therefore tie in the
D006 length filter. Report the mean step reward and arithmetic mean Magni
risk from evaluated samples, excluding history initialization. Figure 5a
uses unpenalized training and validation risks so the curves share a scale.

The adapter uses the pinned online step, update and `get_best_itr` methods.
The upstream CSV label `Test Rewards Mean` carries validation rewards only.
The first validation seed uses index 1, matching the first released reset.
Validation and training have independent counters. Each training reset
checks both upcoming increments. An exhausted block stops the attempt.
The latest complete epoch is the restart boundary. Store only new replay
transitions per epoch to avoid duplicating the entire million-slot buffer.

The user authorized two full epochs on adult#001 for local timing due
to the projected CPU cost. This preliminary measurement informed the
subsequent GPU timing runs. The T09 protocol remains unchanged.

## T08 device comparison — 2026-12-20

The user authorized an isolated CUDA timing run on the local RTX 4070
Laptop GPU. Keep CPU as the default and preserve the CPU results. Use
the same PyTorch release, training settings, D009 patient and repeat,
and D008 horizons. The simulator stays on the CPU. Save the CUDA RNG
state with the CPU, NumPy and Python states and require matching device
metadata for resume. The CUDA wheel and runtime packages live in a
separate uv environment. The project dependency files are unchanged.

The comparison measures wall time. Different random draws and numerical
rounding can change actions, terminal transitions and training reset
counts even with the same initial seed. Keep both results and report
their validation outcomes separately. Do not choose a device based on
which validation risk is lower.

## T08 simulator and inference overhead — 2026-12-20

A short profile of the CUDA run showed repeated pandas lookups for
unchanged parameters in the pinned simulator. After initialization, the
T08 adapter caches patient attributes and pump keys using the original
scalar values. Only T08-owned instances are affected. The pinned equations,
integrator, tolerance, pump rounding and seed increments are unchanged.

Action collection runs without autograd. The subsequent SAC update still
builds gradients at each eligible step. Validation uses inference mode.
The previous GPU run remains the reference for a two-epoch comparison
with the same precision, patient, repeat, step counts and batch size.

## T08 CUDA action transfers and critic derivatives — 2026-12-20

The pinned policy's NumPy interface copies all forward outputs back to
the CPU. For T08 CUDA rollouts, call the same forward method and copy
only the action. The policy keeps the same sampling and deterministic
branches. Target value estimates still use the released soft update.
Their detached TD targets do not require an autograd graph.

The Q loss trains the critic with replay actions. On the separate policy
forward pass, retain the derivative of Q with respect to the action.
Computing additional Q parameter gradients here would be redundant because
the deferred Adam step already saved the critic gradients before policy
backpropagation. Disable those parameter derivatives only for this forward
pass, restoring trainability even on failure. Retain them on statistics
batches for the original RL4BG gradient diagnostics. No changes were made
to loss formulas, update order, precision or the pinned checkout.

The action and gradient tests compare the optimized path with the original
policy, including the next random draw, repeated updates and optimizer state.
The full two-epoch comparison is recorded in [compute estimates](compute_estimate.md).

## T08 finite simulator undershoots and timing scope — 2026-12-20

The first 100-epoch attempt on adult#001, repeat 0, stopped after three
saved epochs. A replay of epoch 4 reproduced the [validation error](../results/t08/gpu_20261220T124228058127Z/epoch4_diagnostic.json).
The first negative BG occurred at step 126. There were 2,755 negative
samples and no nonfinite samples in the 2,880-step trajectory. T03 rejects
negative inputs. These simulated values are physiologically invalid.

T08 keeps the T03 path for nonnegative inputs. For finite trajectories
crossing zero it uses the pinned Magni function on each raw sample.
D011 bounds only the logarithm argument. The thresholds in
`config/metrics.yaml` apply to raw samples, including the D012 failure
check. Record negative counts and raw minima, retain the entire horizon
and stop on nonfinite inputs. A failed validation remains in the metrics
and is subject to the unchanged D006 selection rule.

The authorized timing budget is 100 epochs on one GPU because of laptop
runtime constraints. Keep the 300-epoch default and the original T09–T11
protocol. The changed source hashes require a fresh run with the same
patient and repeat. Preserve the earlier attempt. The separate seeded
epoch-zero validation is descriptive and excluded from selection.

## T08 final timing scope — 2026-12-20

The task owner confirmed 100 epochs as the final T08 timing budget under
the allowed deviations in project.md. The [measured throughput](compute_estimate.md)
projects to 6.82 hours for one 300-epoch run and 109.20 serial GPU hours
for a core repeat. The laptop cannot sustain that schedule within the
available time. No additional T08 timing run is planned. Keep 300 as
the default. This decision applies only to T08. Include the reduced
budget and its rationale in the final report.

## T05/T06 audit corrections — 2026-12-20

Checkpoint loading now also accepts the bare MakeDeterministic or
GRUTanhGaussianPolicy objects written by upstream `save_itr_params` for
`eval_itr_N.pkl` and `eval_params.pkl`. Mapping snapshots and strict CPU
state-dictionary loading are retained. State-dictionary reconstruction
derives history length from the existing environment configuration.

BGEnv and T05/T06 provenance resolve relative `RL4BG_ROOT` values against
the repository root and preserve absolute paths. The pinned checkout stays
unchanged. No seed allocation, metric, protocol, formula or hyperparameter
was changed. T05 documents the inherited repeated low-limit reduction for
split meals; changing that behavior remains subject to owner approval.

## T08 validation seed pairs — 2026-12-20

Under D009, preserve the first validation base at index 1. For one-based
epoch e use base index 2e - 1 and sensor index 2e. Check the last pair
before training and verify every saved pair on resume. The historical
T08 timing runs used stride 1, as documented in the
[compute estimate](compute_estimate.md). Keep those results unchanged.
Training reset behavior and block sizes remain unchanged.

## T09 RL-Scratch training budget — 2026-12-21

The task owner approved 100 epochs per patient for T09. The T08
[timing estimate](compute_estimate.md) projects 61.41 GPU hours for nine
300-epoch runs. At the measured 100-epoch rate the same nine patients
would take about 20.35 hours, excluding evaluation. Report the shorter
horizon when comparing results with the paper.

Use repeat 0 for all six D010 targets and three transfer sources.
Keep D008 step counts, D006 selection and D009 bounded allocation.
Each validation uses a separate stride-2 pair. Training reset counts
vary. Retain failed attempts and stop the affected run on exhaustion.
The 300-epoch default and other tasks remain unchanged.

## D009 T09 supplemental training allocation — 2026-12-22

The task owner approved separate training seeds for the recovery of
adolescent#002, repeat 0. The [original attempt](../results/t08/gpu_20261222T013333014795Z/metadata.json)
completed 79 epochs and 455,040 steps with 449,281 updates. The scenario
counter advanced 11,081 times, including 11,002 terminal resets. The
sensor guard stopped epoch 80 before index 11,111. Retain this failure
and all original files. The discarded partial epoch contributes no
updates to the resumed state.

The original one-million training range has only ten unassigned values.
Expanding all blocks would move other patients and repeats. Reserve
3,000,000 through 3,120,982 inclusive as a training-only exception,
outside all three standard ranges. It is exclusive to this continuation
and does not change any existing interval, launch offset or test pairing.
The [recovery plan](../config/t09_continuation.yaml) fixes the scope.
Index 0 is the initial counter. At most 21 × (5,760 + 1) = 120,981
increments are possible for epoch starts and terminal or path resets.
Reserve one further increment for the final sensor.

Restore the complete epoch 79 state and replay with the original
metadata checks. Change only the training seed counter at the next
epoch boundary. Epoch 80 starts at scenario 3,000,001 and sensor
3,000,002. Keep D009 validation pairs indexed by absolute epoch, D008
step counts, reward, reset behavior and D006 selection over all 100
epochs. The new training streams change the subsequent trajectory.
Report the interruption and this allocation when comparing methods.
The continuation is part of the same repeat, never a second sample.
No other method or patient receives this exception.

## T09 execution record — 2026-12-22

The approved laptop budget was one repeat of 100 epochs per D010
patient. This is a reduced-budget run relative to the 300-epoch schedule.
Use the same D008 steps per epoch. The D009 recovery above applies only
to adolescent#002. The three source patients are evaluated separately
and excluded from all target comparisons.

The checkpoint plan records D006 and E4 selections from validation.
Rules selecting the same epoch share a single T06 evaluation on the
same D009 pairs. No test observation participates in model selection.

T06 writes a full raw trace before calling T03. A negative simulator
reading causes T03 to reject the trace and T06 to retain a failed run.
For a separate T09 audit, use the existing T08 finite-undershoot path
only when the error, seeds and full horizon match. Preserve every raw
value, apply the D011 logarithm guard only in the risk formula and count
D012 failures on raw minima. Check all other scores against T06. No
T06 status is changed. Missing samples, nonfinite readings and other
errors prevent the report. These simulation artifacts limit interpretation.

## T09 matched PID subset — 2026-12-22

After coordination with the T05 owner, the T09 owner authorized preparing
the six repeat-0 PID references for T09. The earlier D015 deferral remains
in the historical record. This execution covers only the six targets,
without PID-MA or the rest of the 30-patient protocol.

Use the T05 controller, configuration, validation seed allocator,
refinement routine and output format. Process validation trajectories
in parallel and read results in the original grid order. Rank all
candidates seen so far by median rollout risk and keep the first tie.
Each patient has 27 + 125 + 125 candidates with the same three validation
scenarios. Validation uses the T08 simulator parameter cache and finite
undershoot handling described above. Keep raw minima and failure flags,
including negative simulator artifacts, and reject nonfinite trajectories.
No test seeds or outcomes enter this search. Pass the frozen gains to
T06 and use the same paired T09 audit as for RL-Scratch.

The earlier deferred searches are archived in `results/t09_pid_search`.
A subsequent search was interrupted before selection due to inconsistent
CSV field order for negative traces. Its files remain under
`results/t09_pid_columns_interrupted`. Start all six searches afresh
with fixed field order and retain the full validation tables separately.

## T10 RL-MA training and evaluation — 2026-12-22

The task owner approved starting T10 after successful T09 training.
Match T09's reduced budget of 100 epochs on repeat 0 because of the
[GPU time estimate](compute_estimate.md). Use the six D010 targets only.
Train each model from scratch. No source weights or test results enter
training. Keep the full D008 step counts and the D006 selection rule.
Report the shorter training horizon when comparing with the paper.

[Fox et al., section 4](https://proceedings.mlr.press/v126/fox20a/fox20a.pdf)
describes RL-MA as RL-Scratch with automatic meal boluses. Use the signed
T04 ManualBBController meal term shared with PID-MA. The other released
implementation, residual_bolus, handles cooldown and split meals
differently. It stays disabled. See the [T04 limitations](t04_basal_bolus.md)
for repeated low-limit reductions on split meals.

For each five-minute step, preview exactly those five minutes of the
scenario on a copy, use current CGM, and advance the correction cooldown
once, including steps without a meal. Reset the cooldown with the episode.
Negative policy outputs contribute zero insulin under D003. Add the signed
meal term in dose units, floor the sum at zero, and let the pump quantize
and bound delivery. Do not add a second basal dose. On the training path
convert the bolus to the input scale of the T08 environment. Replay stores
the original policy action. The GRU observes the same CGM and delivered
insulin history as RL-Scratch. Validation and T06 use the deterministic
action with the same T04 bolus and exact announcements. The full evaluation
uses the D009 test pairs shared with BB and PID-MA.

## D009 T10 training exhaustion recovery — 2026-12-22

The task owner requested automatic recovery from seed exhaustion during
the six-target T10 repeat-0 batch. Keep each original block unchanged
until the simulator guard rejects a training reset. This exception is
exclusive to RL-MA at 100 epochs. It does not apply to T11. The prior
T09 allocation ends at 3,120,982.

Reserve six training-only intervals from 4,000,000 through 7,599,999.
The [recovery plan](../config/t10_recovery.json) fixes the original batch
order. For zero-based position i, start at 4,000,000 + 600,000 × i
and end at start + 599,999 inclusive. The initial counter occupies
index zero. Even 100 × (5,760 + 1) resets plus the last sensor fit.
For adolescent#002 the first supplemental scenario and sensor are
4,600,001 and 4,600,002. Unused intervals remain reserved.

Retain the failed parent, discard partial-epoch updates and restore the
last complete replay, networks, optimizers, RNG, counters and path length.
Start the next full epoch from the new training counter, with a fresh
meal cooldown as in normal T10 epoch resets. The new random stream changes
the subsequent trajectory. Preserve validation pairs by absolute epoch,
unchanged test seeds, the 100-epoch budget and D006 over the full history.
Report each continuation alongside its failed parent as one repeat.
A validation failure flag alone never changes the allocation.

## T10 matched evaluation and PID-MA subset — 2026-12-23

The task owner authorized PID-MA tuning for the six D010 targets to
complete the T10 comparison. This is repeat 0 only. The separate T05
30-patient experiment remains outside this run. Preserve the T09 PID
table. The T10 command records its frozen PID-MA selections in
`results/pid_ma_gains.csv` for use with T06's explicit gains input.

Use the D015 controller, 140 mg/dL setpoint, basal, T04 meal handling,
initial grid and T05 refinement. Evaluate all 277 candidates per patient
on the same three validation scenarios for ten days each. Take the median
of rollout mean risks. Read parallel results in grid order and keep the
first best score on ties. Keep failed trajectories, apply T08's constant
parameter cache and use its D011 finite-undershoot path. All six gain
selections must be frozen before PID-MA testing.

Evaluate BB, RL-MA and PID-MA on the same 100 D009 test pairs per target
with meal announcements enabled. No test observation enters selection.
The T10 report checks both seeds, controller settings, D006 exports,
PID-MA gains and complete raw horizons. T06 retains failed manifests
and partial summaries. As in T09, allow only the specific T03 rejection
of finite negative glucose with a matching sidecar, full step sequence
and D012 failure counted. Stop on nonfinite samples or unrelated errors.

For project section 8, pool the six targets' 600 rollout means per arm
and run SciPy's two-sided Mood median test separately against BB and
PID-MA. Use the default tie handling and continuity correction. Report
the mean difference in hypoglycemic time as percentage points. These
nominal tests do not account for dependence within a patient or exploit
matching. The core subset and single reduced-budget repeat limit
generalization.

The T10 training run on adolescent#002 exhausted the original block
during epoch 80. The continuation restored 79 complete epochs and
finished epochs 80–100 using the recorded T10 extension. The released
selection for that patient was epoch 55. The original failed run
and the continuation belong to the same repeat.

## T11 transfer learning

Implementation notes for D006, D008, D009, D010 and D012. Use the
T09 release selections at epochs 66 (child), 68 (adolescent) and 94
(adult). These are from the 100-epoch repeat-0 runs. The T09 export
revision and checksums are in `config/t11.yaml`. Each #001 source
initializes only its own #002 and #003 targets. No test data enters
training or selection.

Match the pinned `bgp/rl/rlkit_platform.py` warm start. Load policy,
Q and V weights. Pinned SAC constructs its target by copying V after
loading. Recreate that copy instead of restoring the source target
network. The exports omit replay. Target replay, optimizers, entropy
parameter and counters start fresh. Epoch zero is the source policy
before any target updates. It is excluded from D006 selection.

Follow the project transfer reward for all 50 epochs. Keep resets,
omit the training terminal penalty and add 100 to each training reward.
The upstream launcher retains default reward settings, so the T11
adapter explicitly applies D012. Validation and testing use unbiased
negative Magni risk. Keep 5,760 and 2,880 training and validation
steps per epoch. Use T08 seed guards with no supplemental allocation.
A capacity error stops the run and preserves earlier checkpoints.

Evaluate transfer at 0, 5, 10, 25 and 50 epochs plus the validation
selection. Reuse an identical point once. Compare scratch at 5, 10,
25 and 50 using T09 checkpoints. Scratch has no archived epoch-zero
policy. Keep the separately selected T09 result as the reference.
Use 100 matched ten-day T06 rollouts per target and point. Preserve
failed T06 status and count full finite undershoots via the T08 D011
path. For Figure 6 count strict wins against each patient's median PID
risk over its paired test set. Report pooled risk and failure rate.
The team has not fixed the tolerance for risk closeness. Do not infer
a pass threshold from the example in TASKS.md.

## T11 Colab interruption and local continuation — 2026-12-23

The Colab quota interrupted the T4 batch after child#002 completed 50
epochs and child#003 completed 21. The task owner approved continuing
the remaining 229 epochs on the local RTX 4070 Laptop GPU. The imported
ZIP SHA256 is 3ab8456bc0e622c1e1d9875c4dd135db30b4ede4584456643ab2b158f519a604.
Preserve the original archive and the complete child#002 run.

For child#003, retain the first 21 epochs as the T4 prefix. The local
resume copies carry the destination runtime metadata. The original
metadata, parent file hashes and epoch boundary are in migration.json.
The importer checks the source, training revision, configuration,
software and seeds, allowing only the recorded GPU, driver, Linux
platform and Python 3.12 patch change. Verify all saved training state
against the original before restoring. The first local epoch is 22.
The new GPU may produce a different numerical trajectory after the
boundary. Count the continuation as one repeat and retain all validation
outcomes. The four remaining targets start from their T09 source models.
No patient restarts from epoch zero after partial training.

## T11 evaluation audit — 2026-12-23

The CPU evaluation used eight workers and 59 distinct groups. T06 kept
its failed manifests, including ten groups whose partial summary only
contained a header. Concatenating those empty frames with recovered
rows changed the rollout ID dtype and stopped the first report build.
All 5,900 test pairs matched the T09 PID reference by patient, repeat,
rollout ID, scenario seed and sensor seed. For empty summaries use the
recovered numeric rows directly. Keep strict pairing and duplicate checks.
Rebuilding from the saved files required no additional simulations.
The published manifests use relative checkpoint paths. Local backups
preserve the originals and all 59 checkpoint digests were verified.

The notebook now sets the Agg plotting backend before running the
isolated environment, matching the manual fix in the Colab session.
A separate timing probe used CUDA inference. All reported test groups
used the CPU protocol. No timing probe entered the analysis.

## T12 table assembly and significance tests — 2026-12-23

Implementation record for T12 under D011 and D012. No formula, threshold,
metric definition or protocol changed. Aggregation reuses the approved T03
`aggregate_metrics`, so medians, quartiles, mean percentages and failure
rates follow D011 exactly.

**Inputs.** `config/tables.yaml` names one source per arm. Where T06 retained
a failed manifest because T03 rejected a trace with finite negative simulator
glucose, the audited per-rollout tables from T09 and T10 are the input, since
they retain every raw rollout and count D012 failures on raw minima under the
handling already recorded for T08. Arms evaluated without that artifact may be
read directly from the harness `summary.csv` files. A missing input file, a
filter that matches nothing, or the same rollout appearing twice is an error;
no arm is silently empty or partially summarized.

**Mood's median test.** `scipy.stats.median_test` with its defaults
(continuity correction, ties counted below the grand median), matching the
T10 report so the two sets of p-values are comparable.

**Failure rates.** The paper uses a binomial test. With two arms this is
implemented as `binomtest(treatment_failures, pooled_failures, p)` where
`p` is the treatment's share of pooled rollouts: under equal failure rates
the failures split in that proportion. When neither arm fails, the test is
undefined and the p-value is reported as empty rather than as zero or one.

**Scope limits.** The tests pool rollouts across patients and ignore both
within-patient dependence and the matched scenario design, exactly as noted
for T10. The `core` cohort is the six D010 targets, which is the only cohort
with every method. The 30-patient cohort covers baselines only and remains
incomplete while the full T04 BB and T05 PID/PID-MA protocols are unrun;
arms without results are listed as omitted instead of being imputed.
The command stops when any arm covers fewer patients than its cohort, so a
partial baseline run is never labelled as the 30-patient table.

**RL-Trans.** The transfer arm reads the validation-selected rows of
`results/t11_matched_rollouts.csv`. Intermediate fine-tuning points stay out
of Table 1 and belong to Figure 6.

**Percentages.** The mean percentages from T03 stay in the table. Table 1 of
the paper gives its percentages with interquartile ranges. RL-MA hypoglycemia
is 0.00 (0.0-0.9) and the rows do not sum to 100, so the published values are
medians rather than means. The table therefore also reports our medians, and
only these are subtracted from the paper's values. Mood's test covers risk
and all three percentages for each method pair, as in the paper.

**Hand-check evidence.** On 2026-12-23 the 100 BB rollouts of child#001,
repeat 0, were recomputed from their raw trajectories with an independent
implementation of the Magni formula and the band counts. Every per-rollout
value agreed with the harness `summary.csv` to within 1.1e-14, and the
median risk, mean percentages and failure rate matched both `aggregate.json`
and the T12 table row exactly. This satisfies the TASKS.md hand-check
criterion for T12. The 200 BB rollouts of child#002 and child#003 were also
recomputed from a separate local simulation and matched the published T10
rows to within 1.1e-14.

## T13 figures and replication verdict — 2026-12-23

Implementation record for T13. No formula, threshold, metric or protocol
changed. Every figure reads the committed result tables; none re-runs a
simulation.

**Figures 2 and 3.** One point per test rollout and a median bar per method
and patient, split by whether a method needs meal announcements. Risk uses a
logarithmic axis because adolescent#002 under RL-Scratch and child#002 under
RL-MA are two orders of magnitude above the rest, and a linear axis hides
every other patient. Points are spread horizontally by a seeded uniform
offset so overlapping rollouts remain visible; the spread is cosmetic and
reproducible, and medians are drawn at the true position.

**Figure 5a.** Adult#001, run `gpu_20261222T053200962268Z`. The paper plots
adult#009, which is outside the D010 cohort. Adult#001 is the T08 timing
patient and shows the same validation instability. Average reward is the
negated mean Magni risk from T08's unpenalized training and validation
metrics, so both curves share one scale. The axis is symmetric-logarithmic
because validation reward spans -10 to -1,700.

**Figure 5b.** The four selection rules pooled over the six targets, from
the T09 table. All three validation rules chose the same epoch for every
target, so three of the four bars are one arm.

**Figure 6.** The share of test rollouts strictly below each patient's
median PID risk, by fine-tuning epoch, with the validation-selected
checkpoints drawn as reference lines rather than as points on the epoch
axis, because a selected checkpoint is not a fixed epoch.

**Verdict.** [comparison.md](comparison.md) records a partial replication
under project.md section 8: criterion 1 cannot be evaluated while the
30-patient baseline protocols are unrun, and no part of criterion 2 holds in
full. The RL-MA advantage over BB reproduced with p = 1.6e-14; the
RL-Scratch advantage over PID did not reproduce pooled, though RL-Scratch
has the lower median on four of six patients; the checkpoint-selection
safety effect reversed on a one-rollout difference. The appendix A.5
adolescent#002 degeneracy reproduced closely, at 96.26% hyperglycemic time
against the paper's 97%, falling to 43.5% under transfer against its 39.2%.
No threshold or metric was adjusted to reach this verdict, and the unrun
30-patient protocols are reported as unrun rather than approximated from the
six-patient cohort.

## T16 paired extension implementation — 2026-12-23

Implementation record under D009–D013; no scientific decision, formula,
threshold, checkpoint selection or training setting changed. The separate
T16 adapter scales each consumed scenario action once and keeps both full
T06-format trajectories. It uses T06's frozen-policy loader and test-seed
allocator, and the T08 D011 helper to retain finite simulator undershoots.
Raw failure minima and negative counts remain visible. Initial states,
consumed meal ratios, timestamps and horizons are checked before reporting.

The six committed released T09 selections determine the inputs. Matching
original T09 raw baselines may be reused after protocol and provenance
checks; otherwise the baseline is simulated again. New results and frozen
input copies live in a separate output directory. Failed or incomplete
pairs block publication of a complete cohort. Patient summaries retain
D011 median rollout risk and mean glucose/time percentages. Differences
are increased minus baseline, with time changes in percentage points.
The predetermined example is child#002, rollout 0, first 24 hours, and is
labelled as an example. See [T16 notes](t16_extension.md).

Implementation checks use temporary synthetic fixtures and a small real
simulator compatibility check. The frozen T09 policy files are absent
locally. No full T16 experiment or measured extension outcome is claimed.
