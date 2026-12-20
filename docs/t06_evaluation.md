# T06 evaluation harness

## Status

`src/evaluation.py` and `scripts/evaluate.py` implement the common evaluator.
The complete suite passed with 308 tests. This includes 32 new evaluator
checks, real serial/process equivalence, terminal-horizon checks, frozen
input validation and checkpoint round trips using untrained test fixtures.
No existing tests were changed. The pinned upstream checkout stayed clean.

The full 30-patient BB evaluation (three repeats, 100 ten-day rollouts each)
has **not been run** and its total runtime is not yet measured. PID
evaluation needs the completed T05 search outputs. T08 is absent, so a real
T08 checkpoint integration check is also **not run**. Do not treat successful
unit/smoke checks as completion of these experimental acceptance criteria.

## Command and repeat indices

Run from the repository root using the README uv environment:

```sh
uv run --locked --env-file .env python -m scripts.evaluate --method bb --patient 'adult#001' --seed 0 --rollouts 100 --days 10
```

`--seed` means independent repeat 0, 1 or 2, consistent with the patient/repeat
mapping in D009. It does not mean raw simulator seed zero. For example,
adult#001/repeat 0 starts at test seed 2,666,660. Rollout `i` uses
`block.start + 2*i`, with sensor seed `base + 1`. The entire pair must fit.
The block supports at most 5,555 such rollouts; exhaustion raises an error
instead of spilling into the next patient/repeat. Repeat blocks are disjoint.

The same patient/repeat/rollout indices provide matched test scenarios across
methods. Each rollout constructs a fresh BGEnv and resets a separate
controller. No training or validation seeds are substituted. Reported
effective seeds must match the allocation before any step is taken.

Defaults in `config/evaluation.yaml` are 100 rollouts and ten days, using
up to the local CPU count. `--workers N` selects a positive worker count,
capped at rollout count. Separate spawned processes isolate simulators and
random state. One PyTorch CPU thread per worker avoids nested thread pools;
the setting is recorded, and the caller's thread count is restored in the
serial path. This changes execution resources, not controller parameters.

## Controllers and inputs

| Method | Required input | Announcements |
| --- | --- | --- |
| bb | T04 controller and patient tables | Enabled |
| pid | Selected T05 gains CSV | Disabled |
| pid_ma | Selected T05 gains CSV | Enabled |
| rl_scratch | Selected SAC-GRU checkpoint | Disabled |
| rl_trans | Selected SAC-GRU checkpoint | Disabled |

PID example, after the search has completed:

```sh
uv run --locked --env-file .env python -m scripts.evaluate --method pid --patient 'adult#001' --seed 0 --gains-file results/pid_gains.csv
```

The loader matches method, patient and repeat. If multiple retained source
runs match, select `--gains-run` explicitly; it never chooses coefficients
using evaluation metrics or CSV ordering. The row's declared selection
seeds must fit its validation block, and its target must match the current
controller configuration. Missing tuning output is an error. Published gains
and initial-grid values are not substituted.

RL example, using the path of a selected artifact supplied by training:

```sh
uv run --locked --env-file .env python -m scripts.evaluate --method rl_scratch --patient 'adult#001' --seed 0 --checkpoint checkpoints/selected_policy.pt
```

The checkpoint path above is an example, not an artifact created by T06.
Supported formats are:

- CPU joblib snapshots (`.pkl`/`.joblib`) from the released snapshot format,
  using `eval_policy` before `policy`, or bare GRUTanhGaussianPolicy and
  MakeDeterministic objects as saved in `eval_itr_N.pkl` / `eval_params.pkl`.
  MakeDeterministic wrappers are unwrapped.
- PyTorch policy state dictionaries (`.pt`/`.pth`), either directly or under
  `policy`. They are loaded with `map_location='cpu'`, using the existing T07
  architecture and strict state matching. This is the portable path for
  GPU-trained weights; GPU-bound full-object joblib snapshots are not verified.

Inference uses T07's SACGRUController, original raw history and deterministic
mean action, retaining its single dose-scaling boundary. No model is trained
or randomly initialized as a fallback for an invalid/missing artifact.
State-dictionary reconstruction initializes a network and then strictly loads
every saved weight before it can be evaluated. Its history length is derived
from `history_hours * 60 / sample_minutes` in `config/env.yaml`.

The harness byte-verifies a local checkpoint copy inside the ignored rollout
directory and gives that same frozen copy to every worker. A later change to
the original file cannot silently change policies midway through a run.
Source artifact hashes and selected gain values are recorded in the manifest.

The Python API also accepts `controller_factory` for any controller implementing
the shared reset/act contract. A factory must be importable at module scope
for spawned workers. The caller explicitly sets `announce_meals` for custom
methods and is responsible for its implementation/provenance. RL-MA composition
belongs to T10; it is not silently inferred from an SAC checkpoint here.

## Horizons, units and files

The evaluator uses BGEnv's evaluation reward mode and completes all requested
steps, including after a terminal flag. Ten days means 2,880 five-minute
steps. It never resets within a rollout. Initialization/warmup samples are
excluded from metrics. Catastrophic failure is determined from the unmodified
post-step BG minimum below 5 mg/dL using T03, not from a terminal flag.

The default output directory is:

```text
results/<method>/<patient>/seed<repeat>/
  summary.csv
  aggregate.json
  timings.csv
  run.json
  rollouts/
    rollout_00000.csv
    ...
    inputs/                 # frozen checkpoint copy, for RL only
```

Raw columns are exactly `step,time,cgm,bg,insulin,carbs,reward`. Step indices
start at zero, time is the post-step ISO timestamp, CGM/BG use mg/dL,
insulin is the delivered dose in U after pump limits, and carbs are grams
actually consumed during that step. Requested controller doses and future
announcements do not replace these realized quantities.

`summary.csv` uses the shared seven columns, sorted by rollout ID:
`rollout_id,mean_risk,pct_eu,pct_hypo,pct_hyper,min_bg,failure`.
`aggregate.json` uses T03's median/IQR, mean percentages and failure rate.
Repeated identical inputs produce identical metric files; serial and parallel
raw CSVs and metric files were also checked byte-for-byte.

`timings.csv` separately records rollout ID, base seed, sensor seed, steps
and elapsed seconds. Worker timing includes controller construction/loading,
environment initialization and stepping. `run.json` records evaluation-phase
wall time (including process startup), worker count, budgets, seeds, input
hashes, code/upstream revisions, dirty-tree status, source/configuration hashes,
package versions and platform. Wall times and run metadata are not expected
to be identical between executions and are excluded from metric comparisons.

An existing result directory raises FileExistsError. Use a new `--output-root`
for repeat checks or different selected inputs. The existing Git ignore rule
keeps all raw trajectories and model copies under `rollouts/` out of Git.
Summary and timing files can be tracked without force-adding raw data.

Failed steps retain the partial CSV and a `.failure.json` sidecar. Even a
failure before CSV creation reserves its path through that sidecar. The
parent retains errors and a `partial_summary.csv`, marks the manifest failed,
and re-raises rather than publishing a successful summary with failed cases
excluded. All requested jobs are collected; there are no hidden retries.

## Executed smoke check

The CLI completed two one-day BB rollouts for adult#001/repeat 0 with two
CPU workers. Outputs were retained locally under
`results/t06_smoke_2026-12-20/`; this directory is not committed and is
not a versioned artifact available in a fresh checkout. Each rollout
completed 288 steps; base/sensor pairs were 2,666,660/2,666,661 and
2,666,662/2,666,663. Worker times were approximately 0.50 and 0.51 seconds;
the recorded evaluation phase took approximately 5.90 seconds including
process startup. These are observed smoke timings, not a full-scale compute
estimate. The command was:

```sh
uv run --locked --env-file .env python -m scripts.evaluate --method bb --patient 'adult#001' --seed 0 --rollouts 2 --days 1 --workers 2 --output-root results/t06_smoke_2026-12-20
```

Repeating that exact output path is intentionally rejected. Choose a new
root to repeat it. The reduced budget is explicitly a functional smoke
check, not the full protocol or evidence of replication success.

No long RL training, full PID search or 30-patient experiment was started.
Separate lint/static type analysis was not run; syntax, production line
lengths and `git diff --check` were checked without adding dependencies.
