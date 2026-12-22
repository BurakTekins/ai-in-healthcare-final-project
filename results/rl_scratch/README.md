# T09 RL-Scratch results, 22 December 2026

## Scope and outcome

All nine D010 patients completed repeat 0 with 100 epochs each on an
RTX 4070 Laptop GPU. This budget is one third of the planned 300 epochs.
Each epoch used 5,760 training and 2,880 validation steps. Each patient
reached 570,241 updates. The [training log](training_runs.csv) includes
the failed adolescent#002 attempt and its continuation. After epoch 79
the continuation used a supplemental training allocation documented in
[the decision record](../../docs/decisions.md). Epoch 2 was selected for
that patient before the interruption. The final epoch includes recovery.

The matched comparison covers six targets and 100 ten-day scenarios
per target. The three transfer sources are excluded. Risk is the median
of rollout mean Magni risks, with quartiles in brackets. D011 uses the
released coefficient 3.5506. Each failure is a raw minimum below 5 mg/dL.

| Selection | Risk [Q1, Q3] | Failures | Failure rate |
| --- | --- | ---: | ---: |
| Released | 6.861 [4.954, 11.265] | 1/600 | 0.167% |
| Strict | 6.861 [4.954, 11.265] | 1/600 | 0.167% |
| Minimum validation risk | 6.861 [4.954, 11.265] | 1/600 | 0.167% |
| Final epoch | 7.317 [5.390, 11.257] | 0/600 | 0% |

Released selection had lower median risk than the final epoch. The
expected improvement in failure rate was **not reproduced**. The one
target failure was on adolescent#003. The three validation rules chose
identical epochs for every target. Child#003 also chose epoch 100.
The four rows share scenarios and models. They are paired observations.

## Matched PID comparison

The [PID gains](../pid_gains.csv) were frozen before testing. All 600
PID simulations completed through T06. Patient, repeat, rollout ID,
base seed and sensor seed match the released RL-Scratch arm exactly.

| Method | Median risk [Q1, Q3] | Time in 70–180 mg/dL | Failures |
| --- | --- | ---: | ---: |
| RL-Scratch | 6.861 [4.954, 11.265] | 59.22% | 1/600 |
| PID | 6.385 [5.029, 12.244] | 68.71% | 0/600 |

The expected lower pooled median risk for RL-Scratch was **not
reproduced**. Its median was 7.45% higher than PID's. RL-Scratch
had a lower within-patient median for four of six targets. The pooled
median weights all 600 rollout means and does not count patient wins.
These are descriptive results for one reduced-budget repeat.

| Target | RL-Scratch median | PID median |
| --- | ---: | ---: |
| child#002 | 4.604 | 4.960 |
| child#003 | 11.259 | 12.245 |
| adolescent#002 | 45.521 | 14.828 |
| adolescent#003 | 6.785 | 4.833 |
| adult#002 | 4.703 | 5.369 |
| adult#003 | 6.992 | 7.492 |

See the [matched metrics](t09_vs_pid.csv) and [PID rollouts](t09_pid_rollouts.csv).
The [validation searches](../t09_pid_validation/) covered 277 candidates
per patient and 4,986 ten-day validation simulations in total. All
candidate medians and selections were independently recomputed.
The [deferred attempts](../t09_pid_search/README.md) and the
[interrupted CSV run](../t09_pid_columns_interrupted/README.md)
were excluded from selection. This six-target reference does not
cover the separate 30-patient T05 evaluation.

## Patient results for the released selector

| Patient | Role | Epoch | Median risk | Failures / 100 | Negative BG traces |
| --- | --- | ---: | ---: | ---: | ---: |
| child#002 | target | 92 | 4.604 | 0 | 0 |
| child#003 | target | 100 | 11.259 | 0 | 0 |
| adolescent#002 | target | 2 | 45.521 | 0 | 0 |
| adolescent#003 | target | 95 | 6.785 | 1 | 1 |
| adult#002 | target | 80 | 4.703 | 0 | 0 |
| adult#003 | target | 70 | 6.992 | 0 | 0 |
| child#001 | source | 66 | 20.046 | 1 | 1 |
| adolescent#001 | source | 68 | 2.331 | 0 | 0 |
| adult#001 | source | 94 | 11.183 | 16 | 12 |

Adolescent#002 spent 96.26% of test time above 180 mg/dL despite zero
D012 failures. Adult#001 had 16 failures and remains a high-risk
transfer source. The source networks were retained for T11.

## Audit trail

- [Checkpoint plan](checkpoint_plan.json) links selections to training
  runs, policy hashes, local T11 transfers and T06 output roots.
- [Rollouts](t09_rollouts.csv) contains 1,400 distinct model-scenario
  evaluations across 14 checkpoints. Each row lists all applicable rules.
  Raw trajectories and model files are local and excluded from Git.
- [Patient metrics](t09_patients.csv) expands shared rules. The
  [Figure 5b data](figure5b.csv) pools each rule separately over targets.
  Each arm uses identical patient, repeat, rollout, base and sensor keys.
- T06 completed 11 checkpoints normally. Three have failed manifests
  because T03 rejected 14 traces with finite negative simulator values.
  All 4,032,000 steps were present. The separate T09 report checked
  1,386 scores against T06 and applied the existing T08 D011 handling to
  the remaining 14. Negative values are simulator artifacts. All are
  retained as failures. T06 partial summaries and statuses are unchanged.
- The [interrupted child#002 test](../t09_interrupted/README.md) was
  restarted before the first trajectory was recorded. It contributes no
  extra sample. See the [reproduction instructions](../../README.md#t09-matched-evaluation).
