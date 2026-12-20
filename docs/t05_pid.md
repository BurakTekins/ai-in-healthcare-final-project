# T05 PID controllers and validation tuning

## Implementation status

The controller adapters, validation-only search, persistent run records,
gain export and coefficient comparison are implemented. The full search
was explicitly deferred by the task owner. The full 30-patient evaluation
uses the T06 harness, merged into dev in PR #13. T05's replication
acceptance criteria have therefore **not been evaluated**. No tuned
`results/pid_gains.csv` or full `results/pid/` and `results/pid_ma/` results
have been generated. Do not substitute the smoke record or published gains
for those outputs.

## Controller contract

`PIDController(kp, ki, kd)` and `PIDMAController(kp, ki, kd)` implement the
shared `reset(patient_params)` and `act(obs, info)` contract. They read CGM
from info and return a nonnegative five-minute insulin dose. Patient basal
is in U/min. The configured target and coefficients belong to the signed
error convention in D005:

```text
error = target - cgm
integral += error
derivative = error - previous_error
signed_pid_rate = kp * error + ki * integral + kd * derivative + basal
```

The released `bgp.rl.pid.PID` computes these terms. Integral and previous
error start at zero and reset for every new rollout. Gains must be finite
and nonpositive; zero is supported for component checks, while the
logarithmic search requires strictly negative gains. Negative PID outputs
still advance the original integral and previous-error states. There is no
new anti-windup rule or absolute-value derivative.

PID returns `max(0, signed_pid_rate * sample_minutes)`. PID-MA uses the
unchanged stateful `BasalBolusController.meal_bolus` from T04:

```text
dose = max(0, signed_pid_rate * sample_minutes + meal_bolus(carbs, cgm))
```

Call `act` exactly once per step. Do not clip the PID component before
adding the signed bolus, and do not add the BB basal a second time. The
T04 cooldown, correction, low-limit reduction and exact announcements
are retained. PID-MA requires `announce_meals=True` in BGEnv; PID requires
no announcements. The environment performs the U-to-U/min conversion and
retains pump quantization and limits.

### Split meals and the low-limit reduction

The reused T04 helper subtracts `(140 - cgm) / CF` on every call with
positive announced carbohydrates and CGM below 140 mg/dL. This reduction
has no cooldown; the 180-minute cooldown gates only the positive
hyperglycemia correction. A meal split across multiple five-minute
announcement windows can therefore receive the low-limit reduction more
than once. At fixed CGM below 140, two positive portions subtract one
additional `(140 - cgm) / CF` from the signed bolus sum.

The audit reported approximately 1.12 U less insulin for a 50 g meal at
CGM 100 mg/dL on adult#001 when split rather than announced once. This is
an audit observation, not a new rollout result; delivered PID-MA insulin
also depends on PID state, the final zero clamp and pump limits. The helper
behavior is preserved. Changing it requires owner approval and a scientific
decision.

## Approved scientific choices

[D015](decisions.md#d015--pid-tuning-and-controller-consistency--2026-12-20)
records the owner's approval before dependent tests and implementation.

| Item | Released scripts | T05 behavior |
| --- | --- | --- |
| Target/basal | Tuner: 120 without basal; evaluation: 140 with basal | 140 with patient basal in both stages |
| Candidate objective | Mean of rollout-mean risks | Median of rollout-mean risks as required by T05/D011 |
| Refinement helper | `update_grid_dict` called but absent in the pinned checkout | Explicit negative logarithmic refinement approved by the owner |
| PID-MA bolus | Upstream residual-bolus branch | Unchanged T04 helper, as required by the shared task interfaces |

These are disclosed choices, not a claim to reproduce the missing helper
or exactly reproduce every script default. See D005 for the formula
differences between the paper summary and the released PID implementation.

`config/pid.yaml` preserves the released initial grids, three rounds, three
validation rollouts and ten days per rollout. After a round, five points
per gain are centered exactly on the best-so-far gain in log magnitude.
The first log10 half-width is 1 (a factor of ten either side), then halves.
All signs remain negative. Global best ties keep the first candidate.

## Validation data and reproducibility

`src/pid_tuning.py` obtains seeds only from the selected patient's D009
validation block. Base seeds use `block.start + 2 * rollout_id`; the paired
sensor seed is base + 1. Both must fit before the simulator is constructed,
and reported effective seeds must match. The same scenarios are reused
across candidates, rounds and methods. Other patients' validation blocks
and the test range are rejected.

Each rollout builds a fresh environment and controller and uses the T02
meal generator. The entire horizon is scored despite terminal flags,
without automatic resets. The objective is the median of arithmetic mean
Magni risks from true BG; it is independent of reward penalties and CGM.
No test results or paper coefficients participate in selecting candidates.

The CLI creates a new run directory and preserves it after success,
exceptions or interruption. It records configuration, validation seeds,
code/upstream revisions, dirty-tree status, source/configuration hashes,
package versions and platform. Each completed rollout is appended before
the next starts. Candidate medians are separate from rollout rows.
Failures identify the active round, gains, rollout and seed and are
re-raised, not silently excluded. Existing run directories are rejected.

## Commands and outputs

From the repository root, preview a search:

```sh
uv run --locked --env-file .env python -m scripts.tune_pid --method pid --patient 'adult#001'
```

The default plan has 27, 125 and 125 candidates, three validation rollouts
per candidate, and ten days per rollout: 2,393,280 simulator steps for one
patient/method/repeat. A plain invocation does not run the search or write
selected gains.

Only after authorization for the full search, execute with a new directory:

```sh
uv run --locked --env-file .env python -m scripts.tune_pid --method pid --patient 'adult#001' --repeat 0 --run --output-dir runs/t05-pid-adult001-repeat0
```

Use `--method pid_ma` for its independently tuned coefficients. Repeat
indices are 0, 1 and 2. Use one writer at a time for a shared gains CSV.

The run directory retains `run.json`, `rollouts.csv`, `candidates.csv` and,
on success, `paper_comparison.csv`. The CLI appends a complete selection to
`results/pid_gains.csv`, or a path supplied with `--gains-output`. Existing
rows are preserved; an incompatible CSV schema is rejected. Coefficients
can then be loaded by T06 using method, patient, repeat and source run.

`config/pid_paper_gains.csv` contains the published coefficients for all
30 patients in [Fox et al., Tables 4 and 5, Appendix A.3](https://proceedings.mlr.press/v126/fox20a/fox20a.pdf#page=26).
It is reference data, not tuned project output. The comparison reports each
coefficient's signed difference and ratio; comparing coefficients alone
does not establish replication success.

## Executed checks

The T05 tests cover released PID state/output equivalence, reset, signed
composition and cooldown, invalid inputs, physical one-day trajectories,
validation block isolation, the extra sensor increment, log refinement,
median versus mean selection, stable ties, full terminal horizons,
failure retention, append-only exports and the plan-only CLI.

The initial complete suite on this branch passed with 276 tests. Existing
tests and the pinned upstream checkout were left unchanged. Upstream and
dependency deprecation warnings remain. `git diff --check` and Python
syntax/production line-length checks passed. Separate lint/static type
analysis was not run; no new tools or dependencies were installed.

`results/t05_pid_smoke_2026-12-20.json` records a real one-day functional
check of both controllers on adult#001, repeat 0, base validation seed
1,666,660 and sensor seed 1,666,661. It uses the middle initial-grid gains
(-1e-4, -1e-6, -1e-3), **not tuned gains**. Each condition completed 288
steps with finite metrics. The record includes settings hashes and environment
provenance. This single-day check is not a test-set experiment, a tuning
result, or evidence that the paper's pooled risk targets were replicated.
