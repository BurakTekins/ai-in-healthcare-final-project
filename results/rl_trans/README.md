# T11 transfer comparison

Six simulated targets received 50 fine-tuning epochs each, starting from
their age group's T09 source. The T09 scratch budget was 100 epochs per
target. These budgets exclude source training. Both methods used repeat 0
and the same 100 ten-day test scenarios per target. D006 selected each
policy on validation data.

## Selected policies

| Method | Median risk (IQR) | In range | Below range | Above range | Failures | Below target PID median |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RL-Trans | 6.847 (5.443–13.601) | 66.17% | 1.99% | 31.84% | 0/600 | 39.00% |
| RL-Scratch | 6.861 (4.954–11.265) | 59.22% | 1.29% | 39.49% | 1/600 | 56.17% |

Transfer's pooled median risk was 0.20% lower. The team has no agreed
closeness threshold. The two methods had similar pooled medians, with
substantial variation by patient. Transfer improved median risk on the
two adolescent targets. Scratch had lower risk on the other four.
Transfer increased mean time in range by 6.95 percentage points and
increased mean hypoglycemic time by 0.70 points.

| Target | Transfer epoch | Transfer median risk | Scratch epoch | Scratch median risk |
| --- | ---: | ---: | ---: | ---: |
| child#002 | 3 | 6.264 | 92 | 4.604 |
| child#003 | 42 | 14.176 | 100 | 11.259 |
| adolescent#002 | 50 | 14.672 | 2 | 45.521 |
| adolescent#003 | 42 | 4.733 | 95 | 6.785 |
| adult#002 | 40 | 5.391 | 80 | 4.703 |
| adult#003 | 47 | 7.209 | 70 | 6.992 |

## Failures during fine-tuning

Each cell counts test trajectories with raw minimum glucose below 5 mg/dL
out of 600. Epoch zero uses the source policy before fine-tuning.

| Target epoch | RL-Trans | RL-Scratch |
| ---: | ---: | ---: |
| 0 | 297 | Unavailable |
| 5 | 295 | 300 |
| 10 | 376 | 339 |
| 25 | 78 | 330 |
| 50 | 3 | 44 |

Evidence for an early safety advantage is mixed. Transfer had five fewer
failures at epoch 5 and 37 more at epoch 10. The larger reductions at
epochs 25 and 50 occurred later. Even the selected models' zero observed
transfer failures cannot establish safety beyond these simulated scenarios.

## Reproduction and audit

- [Figure 6 data](../rl_trans_by_epoch.csv) reports the share of individual
  risks strictly below the corresponding patient's PID median.
- [Matched rollouts](../t11_matched_rollouts.csv) contains 3,500 transfer
  and 2,400 intermediate scratch rows. The selected adolescent#002
  transfer policy is also its epoch-50 point. It appears once in the
  raw table and contributes to both summaries.
- For selected scratch policies, filter [T09](../rl_scratch/t09_rollouts.csv)
  to target rows whose pipe-separated rules include the token `released`.
  The [PID reference](../rl_scratch/t09_pid_rollouts.csv) uses the same pairs.
- The six selected transfer groups completed normally. Across all 59
  groups, T06 marked 34 failed due to 1,917 finite negative traces.
  All were retained as failures under D011 and D012. The 5,900 new
  simulations include 2,062 failures across distinct evaluation points.
  This count combines methods and epochs and is unsuitable as a selected
  policy failure rate.
- [Run instructions](../../README.md#evaluate-locally) and
  [decisions](../../docs/decisions.md#t11-transfer-learning) describe the
  frozen inputs, T4 to RTX 4070 continuation and CPU evaluation.
  Checkpoint paths in published manifests are checkout-relative.
  Raw trajectories and models remain local.
