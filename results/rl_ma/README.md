# T10 matched evaluation

RL-MA adds the T04 basal-bolus controller's announced meal bolus to the
SAC-GRU dose and floors the sum at zero. Each of six simulated targets
used 100 training epochs and repeat 0. Validation determined policy and
PID-MA gain selection. Each method then ran the same 100 ten-day test
scenarios per target.

| Method | Median risk | Mean time in range | Mean time below range | Failures |
| --- | ---: | ---: | ---: | ---: |
| RL-MA | 4.765 | 62.06% | 1.59% | 12/600 |
| BB | 7.398 | 70.35% | 3.53% | 0/600 |
| PID-MA | 6.319 | 74.74% | 2.01% | 0/600 |

RL-MA met both directional T10 criteria. It had lower median risk than
both references and 1.94 percentage points less hypoglycemic time than
BB. Its time in range was lower than either reference. Evidence for the
section 8 risk criterion was **partial**. The two-sided Mood median test
was significant against BB (p = 1.61e-14) and inconclusive against PID-MA
(p = 0.326). The pooled tests ignore matching and within-target dependence.

All 12 failures occurred on child#002. T06 marked that RL-MA group
failed and summarized 90 runs. Ten complete traces contained finite
negative simulated glucose values. The D011 audit retained the raw
minima and counted all ten as failures. The tables include all 1,800
traces. The original failed manifest and partial summary remain available.
The six PID-MA manifests use repository-relative gain paths. Original
manifests are backed up locally and the gain file hashes are unchanged.

See [policies](selected_policies.csv), [matched scenarios](matched_rollouts.csv),
[per-target results](patients.csv), [pooled results](cohort.csv) and
[comparisons](comparisons.csv). The [protocol notes](../../docs/decisions.md#t10-matched-evaluation-and-pid-ma-subset--2026-12-23)
cover the adolescent#002 seed extension and single-repeat design.
