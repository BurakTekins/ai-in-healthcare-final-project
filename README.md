# AI in Healthcare final project

We replicate [Fox et al. (2020)](https://proceedings.mlr.press/v126/fox20a/fox20a.pdf) on simulated patients and evaluate how the trained RL-Scratch models respond to 20% more carbohydrates per meal. See [project scope](project.md), [tasks](TASKS.md) and [scientific decisions](docs/decisions.md).

## Agent setup

The assigned agent handles setup from the repository root. Team members can give the agent a single instruction:

> Read AGENTS.md and the required project documents, complete the README agent setup, then work on my assigned task. Preserve local work and report any setup blockers.

Run these steps on the first code or experiment task in a checkout. Repeat after dependency or upstream revision changes. Documentation-only tasks do not need an environment.

1. Check `git --version` and `uv --version`. Use existing tools. If uv is missing, use a project-local uv executable from the official [uv releases](https://github.com/astral-sh/uv/releases) for the current OS and architecture. Keep it in the ignored `.tools/` directory and invoke it by path. Do not change global packages, shell profiles or user Git settings.
2. Run `uv sync --locked`. uv manages Python 3.12 and the local CPU environment in `.venv`. Do not regenerate the lockfile during setup or install the upstream requirements.
3. If `.env` is absent, copy `.env.example` to `.env` using `cp .env.example .env` on Linux/macOS or `Copy-Item .env.example .env` on PowerShell. Preserve any existing file and never print its contents. Use its configured `RL4BG_ROOT` for the checkout. The commands below use the default path.
4. Only when the checkout path does not exist, run both commands below. If it already exists, skip both and verify it in step 5.

```sh
git clone https://github.com/MLD3/RL4BG.git vendor/RL4BG
git -C vendor/RL4BG checkout --detach c9e2189d44566d195bacb2e2d3b6d3a9aed1faed
```

5. Verify that the upstream directory is its own Git checkout, HEAD matches the exact revision above and the working tree is clean. If any check fails, report the mismatch and leave the directory untouched. Never reset, overwrite or delete an existing checkout.

```sh
git -C vendor/RL4BG rev-parse --show-toplevel
git -C vendor/RL4BG rev-parse HEAD
git -C vendor/RL4BG status --porcelain
uv pip check
```

6. Run the environment checks below when permitted by the task instructions. Report skipped checks as **Not run**. Do not start training or full experiments during setup.

## Run the environment checks

```sh
uv run --locked --env-file .env python -m pytest -q tests/test_setup.py
```

This imports the training components and runs one simulated step with an untrained GRU policy. It does not train a model or produce experimental results. Use the same uv prefix to run project scripts. The upstream launcher's debug mode shortens training and defaults to CUDA.

## Dependencies

Edit `pyproject.toml` only for approved dependency changes. Regenerate both tracked dependency files and verify the environment.

```sh
uv lock
uv sync --locked
uv export --frozen --no-hashes --no-emit-project --emit-index-url -o requirements.txt
uv pip check
```

Use the lockfile for team installs. The requirements export is provided for reference and cannot encode uv's per-package index selection.

## T00 project contracts

The shared environment adapter is in `src/env.py`. The controller protocol
is in `src/controllers/base.py`. D010 transfer sources and comparison
targets are recorded in `config/patients.yaml`. See the
[T00 inventory](docs/t00_setup.md) for upstream modules, verified compatibility
and pending team acceptance checks.

D009 seed blocks are configured in `config/seeds.yaml`. Use
`src.seeds.seed_block(split, patient_name, repeat)` with split `training`,
`validation` or `test` and repeat 0, 1 or 2. Each patient/repeat receives
11,111 seeds per split. `block.seed_at(index)` checks the effective index,
including initialization and subsequent reset increments, and raises
`ValueError` on exhaustion. T06/T08 must call this check before passing
effective seeds to upstream; the helper does not intercept upstream resets.
Methods and T16 use the same test patient/repeat/index for paired scenarios.
See the D009 allocation record for ordering, examples and resume requirements.
Before returning any block, `seed_block` validates that both configured
offsets translate the training range's start and end to the corresponding
validation/test bounds and that all three split intervals are disjoint.
Missing or inconsistent offsets raise a configuration error.

Run setup and contract checks from the repository root:

```sh
uv run --locked --env-file .env python -m pytest -q
```

If uv was installed locally using the setup fallback, replace `uv` with its
executable path under `.tools/`. In restricted environments, set
`UV_CACHE_DIR=.tools/uv-cache` to keep its cache inside the project.

## T01 simulator environment

`BGEnv` wraps the pinned simulator for all 30 patients. Observations have
shape `(48, 2)` with CGM in mg/dL and delivered insulin in U per five-minute
step. `step` accepts a physical dose in U. The original flat rate history
is retained in `info['raw_obs']` for released policy inference.

```python
from src.env import BGEnv

env = BGEnv("adult#001", seed=2666660, meal_generator=None)
env.set_reward_mode("evaluation")
obs, info = env.reset()
basal_dose = info["patient_params"]["basal"] * 5
obs, reward, terminated, truncated, info = env.step(basal_dose)
```

Run the example through the README uv environment so `RL4BG_ROOT` and the
bundled imports are available. `None` selects the released stochastic meal
generator pending T02 validation. A supplied bundled `Scenario` is copied,
seeded and aligned relative to the initialized episode start, as approved
in the T01 decision record. See [the T01 notes](docs/t01_env.md) for reward
modes, seeds and meal-announcement timing.

`reset()` deliberately replays the constructor seed. Before T08 training,
the integration must supply a newly allocated seed for each new training
episode, including epoch and terminal resets; calling this method alone
does not advance seeds. This training integration remains pending.
Missing or blank `RL4BG_ROOT` now raises a setup error directing callers to
load `.env`; a missing or invalid checkout path raises `FileNotFoundError`
with the same setup guidance.
Relative `RL4BG_ROOT` values are resolved against the repository root,
including in T05/T06 provenance; absolute checkout paths are preserved.

Generate the no-meal, zero-insulin versus basal-only sanity figure:

```sh
uv run --locked --env-file .env python -m scripts.plot_env_day
```

The checked-in figure and summary are `figures/t01_glucose_sanity.png` and
`results/t01_sanity.json`. Existing outputs are preserved. For a repeat run,
pass new paths using `--output` and `--summary`.

## T02 meal generator

`meal_scenario` configures the released meal generator for a patient. The
default is the paper's six-slot schedule. Passing `time_std_hours` selects three
constant-size meals with that timing deviation, for S3.

```python
from src.env import BGEnv
from src.meals import meal_scenario

env = BGEnv("adult#001", seed=2666660,
            meal_generator=meal_scenario("adult#001", seed=2666660))
```

See [the T02 notes](docs/t02_meals.md) for the validation results and
differences from the paper. Generate the meal distribution figure and summary,
using `--output` and `--summary` for repeat runs:

```sh
uv run --locked --env-file .env python -m scripts.plot_meals
```

## T03 risk and metrics

`src/metrics.py` holds the shared Magni risk and evaluation metrics. Pass true
glucose from `info['bg']` for the evaluated steps only.

```python
from src.metrics import aggregate_metrics, rollout_metrics

summary = rollout_metrics(bg_readings)        # T06 summary columns
table_row = aggregate_metrics([summary, ...])  # median risk, IQR, failure rate
```

Thresholds live in `config/metrics.yaml`. See [the T03 notes](docs/t03_metrics.md)
for definitions and the coefficient evidence. Generate the risk figure:

```sh
uv run --locked --env-file .env python -m scripts.plot_risk
```

## T05 PID and PID-MA

`src/controllers/pid.py` wraps the released signed-error PID. Both PID and
PID-MA use the owner-approved 140 mg/dL target and patient basal during
tuning and evaluation. PID-MA adds the signed T04 meal bolus and clamps
the combined dose once. Settings are in `config/pid.yaml`.

```python
from src.controllers.pid import PIDController, PIDMAController

# Explicit initial-grid gains for a functional check; these are not tuned.
controller = PIDController(kp=-1e-4, ki=-1e-6, kd=-1e-3)
# For PID-MA, use PIDMAController and BGEnv(..., announce_meals=True).
controller.reset(info["patient_params"])
dose = controller.act(obs, info)
```

Preview a per-patient validation-only search without running simulations:

```sh
uv run --locked --env-file .env python -m scripts.tune_pid --method pid --patient 'adult#001'
```

Execution requires an explicit `--run` and a new `--output-dir`. Full
searches have not been run. On completion, the command appends selected
gains to `results/pid_gains.csv` and retains the run records and comparison
with published Tables 4–5. See [T05 notes](docs/t05_pid.md) for the approved
methodological differences, provenance, smoke check and pending full evaluation
through T06.

## T06 evaluation harness

`src/evaluation.py` evaluates BB, PID/PID-MA and selected SAC-GRU policies
on D009 test seeds. `--seed` is the independent repeat index (0, 1 or 2),
not a raw simulator seed. Defaults are 100 ten-day rollouts, with independent
CPU processes. Settings live in `config/evaluation.yaml`.

```sh
uv run --locked --env-file .env python -m scripts.evaluate --method bb --patient 'adult#001' --seed 0 --rollouts 100 --days 10
```

Small smoke checks can request `--rollouts 2 --days 1 --workers 2` and a new
`--output-root`. Existing result directories are preserved. PID methods
require the completed T05 gains CSV (`--gains-file`, optionally
`--gains-run`); RL methods require `--checkpoint`. There is no fallback to
published gains or an untrained policy.

Per-step files go under `results/<method>/<patient>/seed<k>/rollouts/`,
which is ignored by Git. Deterministic `summary.csv` and `aggregate.json`
are separate from `timings.csv` and `run.json`. See
[T06 notes](docs/t06_evaluation.md) for checkpoint formats, custom
controllers, the executed smoke check and unexecuted full experiments.

## T07 SAC-GRU agent

`src/agents/sac_gru.py` wires the released Soft Actor-Critic with the GRU
policy and critics; `config/agent.yaml` holds the hyperparameters and
`src/agents/replay_buffer.py` the transition buffer. T08 supplies the epoch
lengths and moves the algorithm onto its device.

```python
from src.agents.sac_gru import SACGRUController, build_algorithm, build_networks
```

`SACGRUController` implements the T00 controller contract, so a trained
policy plugs straight into the T06 harness. It applies the universal action
scaling because `BGEnv` does not, while `build_algorithm` requires a training
environment that scales itself; see [the T07 notes](docs/t07_agent.md) for
that boundary and for the two library-version adapters.

```sh
uv run --locked --env-file .env python -m pytest -q tests/test_sac_gru.py
```

The [T07 notes](docs/t07_agent.md) include the full SAC update comparison
and the three-epoch adult pilot results. With approval for a long CPU run,
reproduce the pilot using `uv run --locked --env-file .env python -m scripts.t07_pilot`.

## T04 basal-bolus baseline

`src/controllers/basal_bolus.py` wraps the released `ManualBBController`
with the approved D004 settings from `config/controllers.yaml`. Build the
environment with `announce_meals=True`: this baseline needs meal
announcements and silently falls back to basal-only insulin without them.

```python
from src.controllers.basal_bolus import BasalBolusController

controller = BasalBolusController()
controller.reset(info["patient_params"])
dose = controller.act(obs, info)
```

`controller.meal_bolus(carbs, glucose)` returns the signed meal and
correction bolus on its own, for reuse by PID-MA (T05) and RL-MA (T10).
Call either method exactly once per step, because the released cooldown
counter advances on every call. See [the T04 notes](docs/t04_basal_bolus.md)
for the policy, the deviations from `bgp/manual_bb.py` and the smoke check.
The full 30-patient evaluation runs through T06.

```sh
uv run --locked --env-file .env python -m pytest -q tests/test_basal_bolus.py
```

## T08 RL-Scratch training and checkpoint selection

Use the pinned checkout, the locked CPU environment and the repository
root. Long training runs require approval. The final T08 timing run used 100 epochs on CUDA. See the
[measured results and scope](docs/compute_estimate.md). The following
CPU example retains the original 300-epoch protocol.

```sh
uv run --locked --env-file .env python -m scripts.train --method rl_scratch --patient 'adult#001' --seed 0 --epochs 300
```

The seed argument is a D009 repeat (0, 1 or 2). The command prints a run
ID. Use the same arguments and append `--resume RUN_ID` after an interruption.
Keep the original code, settings, environment and all checkpoint files.
Restart repeats the interrupted epoch from the previous completed boundary.
A new invocation without `--resume` creates a separate run.

- `results/t08/RUN_ID/` contains metadata, attempt history, epoch metrics,
  four selection outcomes and Figure 5a.
- `checkpoints/t08/RUN_ID/` is local and ignored. Human-readable epoch 1
  corresponds to `itr_0.pt`. Each checkpoint contains network and optimizer
  states, validation measurements, random states and that epoch's replay
  transitions. Recovery rebuilds the ring buffer from consecutive files.
- `selection.json` reports one-based epochs. Use `released` for D006.
  `fallback` and `threshold` explain its glucose filter. The E4 alternatives
  are `final`, `minimum_risk` and `strict`. A null strict epoch means no
  recorded trajectory remained inside the inclusive 30–1,000 mg/dL band.

See [compute estimates and limits](docs/compute_estimate.md) before planning
a full run. T08 uses the released scaled training environment with guarded
resets and a separate BGEnv for each validation episode. For one-based
epoch e, validation uses D009 block indices (2e - 1, 2e) for the base
and sensor. Keep the original code for historical stride-1 checkpoints.
Confirm training seed capacity with the task owner before a 300-epoch run.

### Optional T08 GPU comparison

The default training device remains CPU. To reproduce the authorized
Linux CUDA comparison, use a separate project-local uv environment and
keep the CPU lockfile and `.venv` intact. The first two commands prepare
the environment once. The NVIDIA driver must be available to the process.

```sh
export UV_PROJECT_ENVIRONMENT=.tools/t08-gpu
uv sync --locked --no-install-package torch
uv pip install --python .tools/t08-gpu/bin/python 'torch==2.5.1+cu124' --index https://download.pytorch.org/whl/cu124
uv pip check --python .tools/t08-gpu/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
OMP_NUM_THREADS=4 uv run --no-sync --env-file .env python -m pytest -q tests/test_training_device.py
# With permission for two epochs
uv run --no-sync --env-file .env python -m scripts.train --method rl_scratch --patient 'adult#001' --seed 0 --epochs 2 --device cuda
unset UV_PROJECT_ENVIRONMENT CUBLAS_WORKSPACE_CONFIG
```

Use the GPU environment and `--device cuda` again to resume a GPU run.
The CLI requires CUDA when requested. It prefixes new GPU run IDs with
`gpu_` and records device details in the run metadata. Keep `--no-sync`
for this isolated environment because the project lock selects CPU Torch.
The GPU package inventory for the measured run accompanies its metrics.

### Export a T08 policy for T06

After selection, set `run_id` to the run directory name and `epoch` to
the one-based released epoch in `selection.json`. Export the policy on CPU.

```sh
directory="checkpoints/t08/$run_id"
uv run --locked --env-file .env python -m scripts.export_policy \
  "$directory/itr_$((epoch - 1)).pt" "$directory/selected_policy.pt"
```

The export contains policy weights, epoch and run metadata. It refuses
to overwrite a file. Keep the original checkpoint sequence for resuming.

## T09 recovery for adolescent#002

See the [D009 exception](docs/decisions.md#d009-t09-supplemental-training-allocation--2026-12-22).
Use the original T09 revision and T08 GPU environment, including the same
driver and pinned upstream checkout. Keep the failed attempt and its
79 checkpoint files in place. The recovery script validates the original
metadata and restores the replay, networks, optimizers and random states.

```sh
export UV_PROJECT_ENVIRONMENT=.tools/t08-gpu
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
uv run --no-sync --env-file .env python -m scripts.t09_continue --check-only
```

With authorization, omit `--check-only` to continue. The script creates a
separate run ending in `_continued` under `results/t08` and `checkpoints/t08`.
The first 79 checkpoint copies carry the continuation metadata alongside
the unchanged original state. After interruption, the same command resumes
from the last complete checkpoint in that archive. Use the continuation's
selection for downstream evaluation, retaining the original failure in
`results/rl_scratch/training_runs.csv`.

## T09 matched evaluation

The [training log](results/rl_scratch/training_runs.csv) identifies one
completed repeat per D010 patient. This run used 100 epochs on the laptop
GPU. See the [T09 report](results/rl_scratch/README.md) for the reduced
budget, recovery and outcome limitations. Use the project CPU environment
for evaluation after training. The following commands require the local
T08 checkpoints and authorization for the full experiment.

```sh
unset UV_PROJECT_ENVIRONMENT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run --locked --env-file .env python -m scripts.t09_evaluate --method rl_scratch --workers 8
uv run --locked --env-file .env python -m scripts.t09_report
```

The first command exports the policies and three T11 network bundles
under `checkpoints/t09`. It checks existing exports and skips existing
evaluation directories, including failed attempts. Inspect all retained
errors even when a rerun skips them. T06 records failed jobs and the
batch exits with an error after attempting the remaining checkpoints.
The report independently checks the raw trajectories, frozen checkpoint
hashes and paired test seeds. It accepts only complete finite traces
with either matching T06 metrics or the documented negative BG error.
Original T06 manifests and partial summaries remain authoritative for
T06 execution status. Preserve local raw data for auditing.

### T09 PID reference

The authorized subset covers PID on the six D010 targets at repeat 0.
Use a fresh results directory for reproduction. The search requires
that both `results/pid_gains.csv` and `results/t09_pid_validation` are
absent. Keep existing runs intact. Use the CPU settings above with the
Linux process pool. Run the evaluation only after all six selections
have been frozen.

```sh
uv run --locked --env-file .env python -m scripts.t09_pid_search --run --workers 16
uv run --locked --env-file .env python -m scripts.t09_evaluate --method pid --workers 8
uv run --locked --env-file .env python -m scripts.t09_report --with-pid
```

The [gains table](results/pid_gains.csv) references each validation
manifest. The [matched results](results/rl_scratch/t09_vs_pid.csv)
summarize the same 600 patient-scenario pairs for both methods. The
full 30-patient T05 experiment and PID-MA remain separate.

## T10 RL-MA

T10 uses [T04 meal boluses](docs/t04_basal_bolus.md), T08 online
training and checkpoint recovery, and T06 evaluation. The
[decision record](docs/decisions.md#t10-rl-ma-training-and-evaluation--2026-12-22)
describes timing, scaling and the reduced 100-epoch budget.

Use the T08 CUDA environment for training. With authorization for the
six runs, start one queue from the repository root. The queue waits for
the T09 training log to show all nine patients completed successfully
on the matching repeat and epoch budget. It stops on failure and refuses
to overwrite an existing T10 batch log.

```sh
export UV_PROJECT_ENVIRONMENT=.tools/t08-gpu
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
uv run --no-sync --env-file .env python -m scripts.t10_queue --wait-for results/rl_scratch/training_runs.csv
```

Read patient and run IDs in `results/t10/training_runs.csv`. Each run
writes metadata and events to `results/t10/RUN_ID/`, then publishes
`metrics.csv` and `selection.json` at completion. The corresponding
`checkpoints/t10/RUN_ID/` holds replay checkpoints and the selected
D006 policy in `selected.pt`. Keep the code and environment unchanged
during training. To recover one interrupted patient, use the same GPU
environment and replace RUN_ID with its recorded ID.

```sh
uv run --no-sync --env-file .env python -m scripts.t10_queue --resume RUN_ID
```

For an authorized full evaluation, return to the locked CPU environment.
Each run uses 100 ten-day test rollouts and writes to
`results/rl_ma/PATIENT/seed0/`. Compare with BB and PID-MA on matching
patients and test seeds. Keep failed runs and report them separately.

```sh
unset UV_PROJECT_ENVIRONMENT CUBLAS_WORKSPACE_CONFIG OMP_NUM_THREADS
uv run --locked --env-file .env python -m scripts.t10_queue --evaluate RUN_ID
```

### T10 seed recovery for the active repeat-0 batch

The December 22 batch runs all #002 targets before #003, in age-group
order within each set. Its launching shell records the original process
exit code in `runs/t10/queue_after_t09.exit` after the process exits.
The separate `t10_seed_recovery` tmux session watches this marker.
The watcher is specific to that batch and requires the same T08 GPU
environment and unchanged code. Never run a second training queue on
these directories. Monitor `runs/t10/recovery.log` and
`results/t10/training_runs.csv`.

The watcher uses `python -m scripts.t10_recovery --watch` under the
same uv GPU command as training. It holds an exclusive process lock
and polls every three seconds. A successful original batch needs no
recovery. Only a matching D009 training exhaustion event, failed CSV
record and original exit code 1 permit handoff. Other errors need
inspection. A read-only restore check is available with
`python -m scripts.t10_recovery --check RUN_ID`.

The [allocation record](docs/decisions.md#d009-t10-training-exhaustion-recovery--2026-12-22)
describes the new streams. The watcher writes a separate run ending in
`_continued`, preserves original checkpoints and starts untouched patients
in their normal blocks. Use the completed continuation for evaluation.
The ordinary T10 resume command expects an original seed block and
must not be used on supplemental runs.

### T10 matched evaluation

See the [six-target results](results/rl_ma/README.md) and
[protocol notes](docs/decisions.md#t10-matched-evaluation-and-pid-ma-subset--2026-12-23).
Use the locked CPU environment. The training checkpoints are local.
For an authorized fresh experiment use a separate output checkout and
keep all existing attempts. The following commands reproduce the six-target
cohort comparison from the completed T10 runs.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run --locked --env-file .env python -m scripts.t10_pid_ma --run --workers 12
for patient in child#002 child#003 adolescent#002 adolescent#003 adult#002 adult#003
do
    uv run --locked --env-file .env python -m scripts.evaluate --method bb --patient "$patient" --workers 8
    uv run --locked --env-file .env python -m scripts.evaluate --method pid_ma --patient "$patient" --workers 8 --gains-file results/pid_ma_gains.csv
done
```

For each completed run in `results/t10/training_runs.csv` use its
RUN_ID in the T10 evaluation command above. The recorded CPU run used
eight workers per patient through `src.t10.evaluate_selected`. Inspect
failed manifests before reporting. The audit retains all complete
finite traces with documented D011 undershoots. Incomplete or unrelated
failures block publication.

```sh
uv run --locked --env-file .env python -m scripts.t10_report
```

The report requires raw T06 CSVs, local trained policies and their
original checkpoints. The published tables can be inspected without
those local artifacts.

## T11 transfer learning

Use [the T11 notebook](notebooks/t11_colab.ipynb) with the matching
private ZIP. The six D010 targets use 50 epochs and repeat 0. Keep
the [execution notes](docs/decisions.md#t11-transfer-learning) with
the results. No T10 files are needed.

### Build the private input package

Place the three T09 `*_001_transfer.pt` exports in `checkpoints/t09/`.
Use the recorded T09 revision in `config/t11.yaml` and the clean pinned
vendor checkout. Keep checkpoints out of Git. The package contains
the project and upstream shallow Git snapshots, the current training
code, tests, lockfile, public environment template and three model
exports. The package includes no local environment file or Git remotes.
Build once and reuse the same archive for the entire experiment.

```sh
uv run --locked --env-file .env python -m scripts.t11_train
uv run --locked --env-file .env python -m scripts.t11_package runs/t11_colab.zip
```

### Run on a Colab GPU

1. Open the notebook in a GPU runtime. Mount your private Drive and
   upload the ZIP when prompted. Check the printed SHA256. Reserve
   at least 6 GB of Drive space and enough runtime disk for CUDA.
2. Run the environment and test cell. It uses Python 3.12 and the
   isolated T08 GPU setup. Stop on any error.
3. With training authorization, set `RUN_TRAINING = True` and run the
   last cell. The first two epochs on child#002 count toward its 50.
   The queue resumes that run and trains the other five in order.
4. Keep a single writer. On disconnect, reopen the notebook with
   the same archive, mounted Drive and matching hardware and runtime.
   Repeat the setup and launch cells. The last complete checkpoint
   restores replay, optimizer, networks, counters and RNG. A different
   driver, GPU, software version, source hash or schedule blocks resume.
   Preserve any interrupted run. Never mix checkpoints from two runs.

### Evaluate locally

Download the T11 folder from Drive with both `checkpoints/t11/` and
`results/t11/` intact. Run from the T11 checkout in the locked CPU
environment. The T09 path must contain its original T08 checkpoints,
checkpoint plan and matched RL-Scratch and PID reports. Full evaluation
requires separate authorization.

```sh
uv run --locked --env-file .env python -m scripts.t11_evaluate \
  --store /path/to/T11 --t09 /path/to/t09-checkout --workers 8 --run
```

The selected T06 runs go to `results/rl_trans/`. Other evaluation
points go to `results/t11_points/`. Preserve failed T06 directories.
The matched summaries are `results/rl_trans_by_epoch.csv` and
`results/t11_matched_rollouts.csv`. Keep the original T09 reports
alongside these files for the selected scratch comparison.

### December 23 local T11 continuation

The one-time `scripts.t11_import` command takes the original December 23
Drive ZIP as its positional argument. Run it only in the matching clean
output layout with the recorded CUDA environment. It refuses existing
T11 output and cache directories. The import has already been performed
for the active run. Keep the original archive and
`results/t11/child#003/migration.json` with its history.

Run individual remaining targets with `scripts.t11_train --run --patient`
under the T08 GPU setup. The local order starts with child#003, then
adolescent#002, adolescent#003, adult#002 and adult#003. Exclude the
finished T4 child#002 from the training queue. The combined results
and checkpoints are under the T11 checkout, so local evaluation uses
that checkout as its store. Avoid concurrent writers.

### T11 results

See the [six-target comparison](results/rl_trans/README.md) for the
selected policies, failure counts and Figure 6 inputs. The released
T09 reference rows are in [the scratch table](results/rl_scratch/t09_rollouts.csv).
Use the exported tables for downstream analysis. Regenerating them with
the evaluation command requires the original checkpoints and raw traces.
The command reuses existing evaluation directories and launches missing
groups, so verify the input store before running it.

## T12 statistics and results tables

`src/tables.py` builds our Table 1 from the per-rollout results and runs the
comparisons listed in project.md section 8. Inputs, cohorts, published values
and comparisons live in `config/tables.yaml`.

```sh
uv run --locked --env-file .env python -m scripts.make_tables --cohort core
```

This writes `results/table1_ours.csv`, `results/table1_ours.md` and
`results/stat_tests.csv`. Use `--cohort all` for the 30-patient baseline
table, which stops until BB, PID and PID-MA cover all 30 patients, `--suffix` to keep a run beside an existing one and `--skip-missing`
to build a partial table while some arms are still being evaluated; omitted
arms are printed and recorded. Risk uses Mood's median test and failure
rates the binomial test, as described in the T12 entry of
[decisions.md](docs/decisions.md).

## T13 figures and comparison with the paper

`scripts/make_figures.py` redraws every T13 figure from the saved results.
Panels, the Figure 5a patient and the rule labels are configured in
`config/figures.yaml`; methods, labels and the patient cohort come from the
T12 `config/tables.yaml`.

```sh
uv run --locked --env-file .env python -m scripts.make_figures
```

This writes `figures/fig2_risk_no_ma.png`, `fig3_risk_ma.png`,
`fig5a_training_curve.png`, `fig5b_selection_failures.png` and
`fig6_transfer_progress.png`. Existing figures are preserved, so pass
`--output-dir` to render beside them. Figure 1 is produced separately by
`scripts/plot_risk.py`.

The claim-by-claim replication analysis, the section 8 verdict and the full
list of deviations are in [comparison.md](docs/comparison.md).

## T16 carbohydrate extension

T16 evaluates the six frozen T09 RL-Scratch target models with the original
meals and with 20% more carbohydrates, using matched test seeds and unchanged
model weights. It writes a separate paired table, time-in-range chart and
predetermined 24-hour example. See [the T16 protocol](docs/t16_extension.md)
for input validation, aggregation, baseline reuse and execution limits.

Preview without running simulations; verify model files when available:

```sh
uv run --locked --env-file .env python -m scripts.t16_evaluate
uv run --locked --env-file .env python -m scripts.t16_evaluate --check-inputs
```

With full-experiment authorization and the six `checkpoints/t09/` policy
exports in place, run once with a new output directory:

```sh
uv run --locked --env-file .env python -m scripts.t16_evaluate \
  --run --workers 4 --output-dir results/t16
```

Use `--store` to read checkpoints and original raw baselines from another
checkout. Existing results and failed attempts are preserved. The full
T16 experiment has not been run during implementation.
