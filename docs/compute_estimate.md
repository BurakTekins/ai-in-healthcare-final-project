# T08 compute estimate

## Sustained GPU timing on adult#001, repeat 0, 2026-12-20

The [100-epoch run](../results/t08/gpu_20261220T125412845433Z/metadata.json) completed in 8,140.066 seconds
on an RTX 4070 Laptop GPU. This includes checkpoint writes and plotting.
The first epoch took 9.777 seconds. The remaining time averaged
82.124 seconds per epoch including overhead. An independent epoch-zero
validation overlapped with the run. The failed attempt is excluded.
This is the final T08 timing measurement. Under the allowed deviations
in project.md, the task owner limited the run to 100 epochs. The measured
throughput projects to 6.82 hours for one 300-epoch run and 109.20 hours
for one core repeat, exceeding the available laptop runtime. All 300-epoch
durations below are projections. The default configuration is unchanged.

| Work per repeat | Runs | Epochs each | Projected serial GPU hours |
| --- | ---: | ---: | ---: |
| RL-Scratch | 9 | 300 | 61.41 |
| RL-MA | 6 | 300 | 40.94 |
| RL-Trans | 6 | 50 | 6.84 |
| Total | 21 | | 109.20 |

One 300-epoch run projects to 6.82 hours using one warm-up plus
299 sustained epochs. Assume scratch throughput for RL-MA and sustained
throughput throughout transfer. Exclude evaluation on test seeds, extra
transfer evaluations and retries. Patient and device differences may
change throughput. Reassess scope before launching other tasks.

### D009 capacity before a 300-epoch run

Each patient and repeat has separate 11,111-seed training and validation
blocks. The [T07 pilot](../results/t07_pilot/20261219T175511510410Z/validation.csv)
advanced the training counter by 279 in three epochs on adult#001.
The [100-epoch GPU run](../results/t08/gpu_20261220T125412845433Z/metrics.csv)
advanced it from 666660 to 667577. At constant rates of 93 and 9.17
increments per epoch, the projections are 27,900 and 2,751 increments
over 300 epochs. Allow for initialization and the final sensor increment.
Reset frequency varies with the policy and patient. Neither projection
guarantees capacity. Confirm the training allocation with the task owner
before launching 300 epochs. On exhaustion, stop and retain the run.

New stride-2 validations use indices 1 through 600 over 300 epochs.
This fixed validation budget is independent of training resets.

### Observed validation outcomes

[Figure 5a](../results/t08/gpu_20261220T125412845433Z/figure5a.png) and the
[metrics](../results/t08/gpu_20261220T125412845433Z/metrics.csv) cover 576,000 training steps,
288,000 validation steps and 570,241 SAC updates. All T08 timing runs in this report used stride 1.
Each epoch's sensor seed became the next epoch's base seed. The reported
risks, Figure 5a and selection outcomes describe that historical schedule.
Keep them separate from new stride-2 validations. The [initial risk](../results/t08/gpu_20261220T125412845433Z/epoch0.json)
was 116.93. The comparison is descriptive and uses no test scenarios.

| Selection | Epoch | Mean Magni risk | Minimum BG | Maximum BG |
| --- | ---: | ---: | ---: | ---: |
| D006 released and E4 strict | 28 | 8.04 | 47.46 | 329.17 |
| Minimum validation risk | 94 | 7.47 | 25.46 | 333.50 |
| Final | 100 | 31.72 | 13.47 | 317.81 |

All 100 validations ran for 2,880 steps. Of these, 45 met the D012
failure criterion and 42 contained negative simulator values. Negative
values are physiologically invalid and limit interpretation. No training
step had negative BG. The [selector](../results/t08/gpu_20261220T125412845433Z/selection.json)
retained 37 candidates at the 30 mg/dL floor without fallback. Epoch 94
missed that floor despite avoiding D012 failure. The epoch 28 policy
export from itr_27.pt loaded through T06. Its SHA-256 digest is
`f14e0515fc05f2b310919ea1330c17fdccf72f2021effaabaa3c88fabaad00d8`.
See metadata for the base revision and working source hashes.

The [failed attempt](../results/t08/gpu_20261220T124228058127Z/epoch4_diagnostic.json)
stopped during epoch 4 after 256.561 seconds. Its three complete checkpoints
matched the new run exactly for network parameters, optimizer state,
temperature, replay transitions, CPU Torch RNG and shared non-timing metrics.

## CUDA action and gradient optimization, 2026-12-20

The [second optimized GPU run](../results/t08/gpu_20261220T123532591346Z/metrics.csv)
repeated the [previous optimized run](../results/t08/gpu_20261220T122634606721Z/metrics.csv)
on adult#001, repeat 0. Both used the same RTX 4070 Laptop GPU, package
versions, simulator, training settings and validation horizons.

| Measurement | Previous | Latest | Time saved |
| --- | ---: | ---: | ---: |
| Epoch 1, one update | 10.364 s | 9.824 s | 5.22% |
| Epoch 2, 5,760 updates | 86.512 s | 82.513 s | 4.62% |
| Total including reporting | 97.820 s | 93.288 s | 4.63% |

Both epoch checkpoints matched exactly for model weights, optimizer
states, temperature, replay transitions, random states and counters.
All [metrics](../results/t08/gpu_20261220T123532591346Z/metrics.csv)
apart from elapsed time matched. The [selection](../results/t08/gpu_20261220T123532591346Z/selection.json)
again chose epoch 1 under D006. The earlier GPU and CPU files are intact.

The projection for 300 epochs is (9.824 + 299 × 82.513) / 3,600 =
6.86 hours per patient, about 20 minutes below the previous projection.
These estimates rely on one steady-state epoch per run. Neither sustained
throughput nor the full 300-epoch timing criterion has been verified.

## Optimized GPU timing, 2026-12-20

The [optimized run](../results/t08/gpu_20261220T122634606721Z/metrics.csv)
repeated the [previous GPU run](../results/t08/gpu_20261220T120815248639Z/metrics.csv)
on the same RTX 4070 Laptop GPU with the same software versions,
adult#001 repeat 0, 5,760 training and 2,880 validation steps per epoch.

| Timing | Previous GPU | Optimized GPU | Time saved |
| --- | ---: | ---: | ---: |
| Epoch 1, one update | 21.166 s | 10.364 s | 51.0% |
| Epoch 2, 5,760 updates | 96.799 s | 86.512 s | 10.6% |
| Total including reporting | 119.010 s | 97.820 s | 17.8% |

Both checkpoints matched the previous network weights, optimizer states,
temperature, replay data, counters and random states exactly. All epoch
metrics except elapsed time matched. The [selection](../results/t08/gpu_20261220T122634606721Z/selection.json)
again chose epoch 1 under D006. See the [metrics](../results/t08/gpu_20261220T122634606721Z/metrics.csv)
and [Figure 5a](../results/t08/gpu_20261220T122634606721Z/figure5a.png).

Use the second epoch for steady-state estimates. One warm-up plus 299 later
epochs projects to **7.19 hours** per patient versus 8.05 hours previously.
One hundred epochs would take about 2 hours 23 minutes. The core training
projection is about 115 serial hours per repeat under the assumptions
below. These are extrapolations from one pair of two-epoch runs. Sustained
performance, seed capacity and full training time remain unmeasured.

## GPU comparison, 2026-12-20

The [GPU run](../results/t08/gpu_20261220T120815248639Z/metrics.csv)
used the same adult#001 repeat 0, D008 lengths, four CPU threads and
hyperparameters as the [CPU run](../results/t08/20261220T110830740392Z/metrics.csv).
The GPU was an RTX 4070 Laptop with PyTorch 2.5.1+cu124.
See the [environment](../results/t08/gpu_20261220T120815248639Z/metadata.json),
[packages](../results/t08/gpu_20261220T120815248639Z/packages.json) and
[Figure 5a](../results/t08/gpu_20261220T120815248639Z/figure5a.png).

| Measurement | CPU | GPU | Speedup |
| --- | ---: | ---: | ---: |
| Epoch 1, one update (s) | 32.191 | 21.166 | 1.52× |
| Epoch 2, 5,760 updates (s) | 1,575.203 | 96.799 | 16.27× |
| Total with reporting (s) | 1,608.224 | 119.010 | 13.51× |

One steady-state epoch gives a rough 300-epoch projection of
(21.166 + 299 × 96.799) / 3,600 = **8.05 hours per patient**.
With the CPU estimate's assumptions, 15 scratch-length runs plus 300
transfer epochs would take about 129 serial hours per repeat. Sustained
throughput, thermal effects, seed capacity and evaluation time remain
unverified. No 300-epoch measurement was made.

| Epoch | Validation seed | CPU-trained risk | GPU-trained risk | GPU policy replayed on CPU |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1666661 | 108.30414 | 55.32973 | 55.33207 |
| 2 | 1666662 | 102.54077 | 99.95800 | 99.95868 |

To check inference, load each saved GPU policy state into the CPU agent
and call `validate` on the same epoch. The largest absolute difference
was 0.00234. Training followed different trajectories. The scenario
counter reached 666763 on GPU versus 666761 on CPU at epoch 1.
The released selector chose epoch 1 on GPU and epoch 2 on CPU, both
without fallback. The GPU policy still spent over 96% of each validation
above 180 mg/dL. A single repeat cannot establish a quality advantage.

## CPU two-epoch timing, 2026-12-20

The [T08 metrics](../results/t08/20261220T110830740392Z/metrics.csv)
cover a run lasting 1,608.224 seconds on four CPU threads for adult#001, repeat 0.
Both epochs used 5,760 training and 2,880 validation steps.
[Epoch metrics](../results/t08/20261220T110830740392Z/metrics.csv)
exclude checkpoint and reporting time. Epoch 1 took 32.191 seconds with
one update. Epoch 2 took 1,575.203 seconds with 5,760 updates. The combined
run includes about 0.83 seconds of setup and reporting overhead.

A new projection using the second epoch as the steady-state rate gives
(32.191 + 299 × 1,575.203) / 3,600 = **130.84 hours per patient**.
This was a preliminary CPU estimate. One steady-state observation
cannot establish sustained throughput or whether the seed block will last.

| Core work per repeat | Projected serial CPU hours |
| --- | ---: |
| 9 RL-Scratch runs | 1,177.54 |
| 6 RL-MA runs | 785.03 |
| 6 RL-Trans runs of 50 epochs | 131.27 |
| Total | 2,093.84 |

Allow about 87 serial days for one repeat or 262 for three, before test
evaluation. Assumptions and the earlier estimate are below. Store about
4.5 GB per 300-epoch run at the observed checkpoint size.

[Figure 5a](../results/t08/20261220T110830740392Z/figure5a.png)
shows two epochs. All four [selection rules](../results/t08/20261220T110830740392Z/selection.json)
selected epoch 2 without fallback. At epoch 2, 97.05% of validation readings
were above 180 mg/dL. Both validation risks matched the corresponding T07
epochs on the same seeds. This is a reproducibility check on a transfer
source. It cannot establish performance on the six targets.

## Earlier T07-based planning estimate, 2026-12-20

The 300-epoch single-patient timing run has not been measured. The basis
for this initial estimate is the [T07 adult#001 pilot](../results/t07_pilot/20261219T175511510410Z/validation.csv)
with [four CPU threads and PyTorch 2.5.1](../results/t07_pilot/20261219T175511510410Z/metadata.json).
The pilot did not write resumable checkpoints.

Subtracting the initial validation gives 35.094 seconds for epoch 1,
including one update. Epochs 2 and 3 took 1,772.227 and 1,688.649 seconds,
averaging 1,730.438 seconds per epoch with 5,760 updates and validation.
Averaging all three epochs equally would understate the cost of later epochs.
The projection for one scratch run is
(35.094 + 299 × 1,730.438) / 3,600 = **143.73 hours**.

| Core work per repeat | Runs | Epochs per run | Serial hours |
| --- | ---: | ---: | ---: |
| RL-Scratch including three transfer sources | 9 | 300 | 1,293.59 |
| RL-MA targets | 6 | 300 | 862.39 |
| RL-Trans targets | 6 | 50 | 144.20 |
| Total | 21 | | 2,300.19 |

At the same throughput, one repeat takes about 96 serial days and three
take about 288. The estimate uses the scratch rate for RL-MA and the
steady-state rate for all transfer epochs. It excludes baseline work,
test rollouts, extra transfer evaluations, disk writes and failed attempts.
No speedup from concurrent runs or GPUs is assumed. Reassess the scope
with the team before launching the core experiments. No reduction in
patient count, epochs or rollout count has been adopted.
