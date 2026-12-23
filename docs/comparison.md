# Comparison with Fox et al. (2020)

Replication outcome for [the paper](https://proceedings.mlr.press/v126/fox20a/fox20a.pdf)
under the criteria in [project.md](../project.md) section 8. Every number here
comes from a file in `results/`. Our figures are in `figures/`.

**Overall verdict: partial replication.**

One headline claim reproduced clearly (RL-MA against BB), one reproduced in
direction but not significance (RL-MA against PID-MA), one did not reproduce
(RL-Scratch against PID), and the safety claim about checkpoint selection
reversed. The paper's most specific qualitative prediction, the degenerate
RL-Scratch policy on adolescent#002 and its repair by transfer, reproduced
closely. The dominant cause of the differences is scale: one training seed
and 100 epochs on six patients, against three seeds and 300 epochs on thirty.

## 1. What our numbers rest on

| | Paper | Ours |
| --- | --- | --- |
| Patients | 30 | 6 targets (D010), plus 3 transfer sources |
| Training seeds per method | 3 | 1 (repeat 0) |
| RL-Scratch / RL-MA epochs | 300 | 100 |
| RL-Trans fine-tuning epochs | 50 | 50 |
| Test rollouts per patient | 100 × 10 days × 3 seeds | 100 × 10 days × 1 seed |
| Evaluation days per method | 90,000 | 6,000 |

Our six-patient cohort is not the paper's thirty, so absolute numbers are not
directly comparable. We compare direction and ordering, as planned in
project.md section 7. Every arm uses the same 600 patient-and-seed pairs, so
our internal comparisons are matched even where the paper comparison is not.

## 2. Table 1 against the paper

From [table1_ours.csv](../results/table1_ours.csv). Risk is the median of
rollout mean Magni risks with quartiles; percentages are medians across
rollouts, as in the paper. "Paper" is its 30-patient Table 1.

| Method | Our risk [Q1, Q3] | Paper risk | Our Eu% | Paper Eu% | Our Hypo% | Paper Hypo% | Our failure% | Paper failure% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BB | 7.40 [5.18, 13.66] | 8.34 | 73.40 | 71.09 | 2.93 | 2.60 | 0.00 | 0.26 |
| PID | 6.39 [5.03, 12.24] | 8.86 | 70.21 | 71.68 | 0.00 | 1.98 | 0.00 | 0.12 |
| PID-MA | 6.32 [3.34, 10.62] | 8.31 | 77.71 | 76.54 | 1.02 | 3.23 | 0.00 | 0.00 |
| RL-Scratch | 6.86 [4.95, 11.27] | 6.50 | 71.28 | 72.68 | 0.73 | 0.73 | 0.17 | 0.07 |
| RL-Trans | 6.85 [5.44, 13.60] | 6.83 | 69.22 | 71.91 | 1.11 | 1.04 | 0.00 | 0.22 |
| RL-MA | 4.76 [3.10, 8.56] | 4.24 | 70.30 | 77.12 | 0.31 | 0.00 | 2.00 | 0.00 |

The RL rows land close to the paper despite a third of the training: RL-Trans
is within 0.2% of the published median risk, RL-Scratch within 5.6% and RL-MA
within 12.4%. Our baselines are all **better** than the paper's, by 11% (BB)
to 28% (PID). Two documented deviations push in that direction: our BB and
PID-MA announce carbohydrates exactly, with the released script's 20%
estimation error and 5% missed meals disabled, and our PID gains were tuned
at the same 140 mg/dL setpoint and basal rate used at test time. Stronger
baselines make the RL methods look worse by comparison than in the paper,
which is the single most likely reason claim 2 below did not reproduce.

## 3. The four main claims

### Claim 1 — RL-MA clearly beats BB and PID-MA, with almost no hypoglycemia

**Partially reproduced.** Tests from [stat_tests.csv](../results/stat_tests.csv).

| Comparison | Our median risk | p (Mood) | Paper |
| --- | --- | ---: | --- |
| RL-MA vs BB | 4.76 vs 7.40 | 1.6e-14 | RL-MA better |
| RL-MA vs PID-MA | 4.76 vs 6.32 | 0.33 | RL-MA better |

Against BB the result is clear and significant, and hypoglycemic time is
1.94 percentage points lower (means) or 2.62 points lower (medians), matching
the paper's direction. Against PID-MA the direction matches but the evidence
is weak: RL-MA wins on four of six patients and loses badly on adolescent#002
and child#002, which widens the pooled distribution.

The "almost no hypoglycemia" part holds (median 0.31% against the paper's
0.00%), but **our RL-MA failure rate is 2.00% against the paper's 0.00%**.
All twelve failures are on child#002, where ten test traces contain finite
negative simulator glucose. This is the clearest safety disagreement in the
replication and is specific to one patient and one 100-epoch run.

### Claim 2 — Without meal announcements, RL-Scratch beats PID

**Not reproduced.** RL-Scratch median risk 6.86 against PID 6.39, 7.4%
*higher*, p = 0.69 (not significant). Our PID is unusually strong, and
RL-Scratch is damaged by one patient:

| Patient | RL-Scratch | PID | RL-Trans |
| --- | ---: | ---: | ---: |
| child#002 | 4.60 | 4.96 | 6.26 |
| child#003 | 11.26 | 12.25 | 14.18 |
| adolescent#002 | **45.52** | 14.83 | 14.67 |
| adolescent#003 | 6.78 | 4.83 | 4.73 |
| adult#002 | 4.70 | 5.37 | 5.39 |
| adult#003 | 6.99 | 7.49 | 7.21 |

RL-Scratch has the lower median on **four of six patients**. The pooled
median is dominated by adolescent#002, whose risk is three times PID's. The
paper reports the same patient-level ranking advantage for RL-Scratch
(average rank 1.33), so our per-patient result agrees with the paper while
our pooled result does not. Pooling 600 rollouts without accounting for
patient is the reason, and it is the paper's own aggregation.

### Claim 3 — RL-Trans gets close to RL-Scratch with far less data, and is safe early

**Reproduced for performance, not for early safety.**

RL-Trans reached median risk 6.85 against RL-Scratch's 6.86, a 0.2%
difference (p = 1.0), using 50 fine-tuning epochs (1,000 simulated days per
patient) instead of 100 (2,000 days). The team never fixed the closeness
tolerance, so we report the measured difference rather than a pass or fail;
it is far inside the 15% example in TASKS.md.

The early-safety half failed. From
[rl_trans_by_epoch.csv](../results/rl_trans_by_epoch.csv) and figure 6:

| Epoch | RL-Trans failure % | RL-Scratch failure % |
| ---: | ---: | ---: |
| 0 | 49.5 | not archived |
| 5 | 49.2 | 50.0 |
| 10 | 62.7 | 56.5 |
| 25 | 13.0 | 55.0 |
| 50 | 0.5 | 7.3 |

The paper reports 0% failures for RL-Trans with no patient-specific data,
rising to 0.5% at epoch 5. We see 49.5% at epoch 0. Our source models are
far weaker than the paper's: they are 100-epoch models, and adult#001 alone
had 16 failures in 100 test rollouts. A transfer source that is itself unsafe
cannot give a safe epoch-zero policy. The advantage does appear later, at
epochs 25 and 50, which is consistent with the paper's mechanism but not with
its timing.

Figure 6 also shows the paper's data-efficiency shape only faintly: RL-Trans
beats the patient's median PID risk in 13.7% of rollouts at epoch 50 against
RL-Scratch's 0.2%, so transfer is clearly ahead at equal epochs, but both are
far below the paper's 40% at epoch 0. The selected checkpoints do much
better than any fixed epoch (39.0% and 56.2%), which shows the intermediate
points are not the policies anyone would deploy.

### Claim 4 — Safety choices matter, especially checkpoint selection

**Not reproduced; our result reverses.** From
[figure5b.csv](../results/rl_scratch/figure5b.csv):

| Selection rule | Failures / 600 | Rate | Median risk |
| --- | ---: | ---: | ---: |
| Final epoch | 0 | 0.000% | 7.32 |
| Minimum validation risk | 1 | 0.167% | 6.86 |
| Minimum risk, 30 mg/dL floor | 1 | 0.167% | 6.86 |
| Released selector (D006) | 1 | 0.167% | 6.86 |

The paper reports 44.56% failures with final-epoch selection against 0.07%
with the full rule. We see the opposite sign on a far smaller effect: one
failure with validation selection and none at the final epoch. Validation
selection did reduce median risk, by 6.2%, which is the paper's other claim
for it.

Two reasons are visible in our data. First, all three validation rules chose
the **same epoch for every one of the six targets**, so our comparison really
has only two arms, not four. Second, at 100 epochs the final policy is not
the over-trained, unstable network the paper's 300-epoch runs produce; our
[figure 5a](../figures/fig5a_training_curve.png) shows the same violent
validation instability the paper describes, but our runs stop before the late
degradation that makes final-epoch selection dangerous. With one failure in
600 rollouts, this comparison has almost no statistical power (p = 1.0).

### The adolescent#002 finding

The paper's appendix A.5 reports that RL-Scratch uniquely degenerates on
adolescent#002, learning to give no insulin at all, and spends on average 97%
of time hyperglycemic, which transfer reduces to 39.2%. **This reproduced
almost exactly.** Our RL-Scratch spends 96.26% of time above 180 mg/dL on
that patient, with validation selecting epoch 2, and our RL-Trans reduces it
to 43.5%. This is the most precise agreement in the replication and it is
evidence that our training pipeline reproduces the paper's dynamics, not only
its averages.

## 4. Verdict under project.md section 8

| Criterion | Outcome |
| --- | --- |
| 1. Baselines on all 30 patients within ~20% of published median risk | **Not evaluated.** The 30-patient BB, PID and PID-MA protocols have not been run. On our six patients BB is 11.3% below the published median, PID 27.9% below and PID-MA 24.0% below, but that is a different cohort. |
| 2a. RL-MA beats BB and PID-MA, less hypoglycemia than BB | **Partial.** Clear against BB, not significant against PID-MA. |
| 2b. RL-Scratch beats PID | **No** pooled; **yes** on four of six patients. |
| 2c. RL-Trans near RL-Scratch with few epochs and low early failures | **Partial.** Risk matched within 0.2%; early failure rate far higher than the paper's. |
| 3. Final-epoch selection clearly less safe | **No.** The effect reversed and is one rollout wide. |
| 4. Honest reporting of deviations and failed runs | **Yes.** Every failed run, interruption and seed exception is retained and recorded. |

Section 8 calls a replication successful if criterion 1 and at least two of
the three parts of criterion 2 hold. Criterion 1 cannot be evaluated and no
part of criterion 2 holds in full, so the result is **partial**. Under the
same section this is a valid outcome provided it is explained, which is what
this document is for.

## 5. Deviations, and how each could affect the result

Every entry in [decisions.md](decisions.md) that changes what we ran relative
to the paper.

### Scale and protocol

| Deviation | Record | Effect on the comparison |
| --- | --- | --- |
| Six target patients, not 30 | D010 | Pooled medians are dominated by individual patients; adolescent#002 alone decides claim 2. |
| One training seed, not three | project.md section 5 | No averaging over initialization. The paper's Table 2 shows seed selection alone lowers its RL failure rates, so our single-seed failure rates are pessimistic. |
| 100 training epochs, not 300 | T09, T10 budgets | Affects every RL row, and specifically removes the late instability that drives the paper's claim 4. |
| RL-Trans at 50 epochs | T11 | Matches the paper. |
| PID-MA tuned for six targets only | T10 | The 30-patient PID-MA protocol is unrun. |
| 30-patient BB, PID, PID-MA unrun | T04, T05 | Criterion 1 cannot be evaluated. A partial BB run over ten children exists but is incomplete and excluded. |
| No RL-Oracle, Table 2, Figures 4a/4b | project.md section 5 | Stretch scope; not claimed. |

### Scientific and implementation choices

| Deviation | Record | Effect |
| --- | --- | --- |
| Magni c0 = 3.5506 from the released code, not the printed 3.35506 | D011 | The printed value scales all risks by 0.893 and misses the paper's own risk(70) = risk(280) = 25 anchors, so we treat it as a typographical error. Using it would lower every risk we report by about 10.7%, ours and theirs alike. |
| Released checkpoint selector with its fallback, not the paper's strict rule | D006 | Compared directly in figure 5b; both rules chose the same epoch for all six targets. |
| Exact carbohydrate announcements; the released script's 20% estimation error and 5% missed meals disabled | T04 | Makes BB, PID-MA and RL-MA stronger and removes a source of hypoglycemia. Raises our baselines and so works against claims 1 and 2. |
| Bolus dosed at the meal step, not one step later | T04 | Small improvement to all announcing methods. |
| Split meals receive the low-limit reduction twice | T04 limitations | Inherited upstream behaviour, retained unchanged; a possible source of extra BB insulin. |
| PID tuned at 140 mg/dL with basal, matching evaluation | D015 | The released tuning script uses 120 without basal. Our PID is consistently tuned, hence unusually strong, which works against claim 2. |
| Missing `update_grid_dict` replaced by an explicit logarithmic refinement | D015 | Approved methodological completion, not a recovered implementation. |
| PID candidates selected by median rollout risk, not mean | D015 | Matches D011; differs from the released script. |
| Meal generator kept as released, adults assumed age 45 and height 177 cm | D007, D014 | Mean daily carbohydrates sit 6.5% above the paper's stated BMR-derived estimate. Affects all methods equally. |
| Modern dependency stack: Python 3.12, NumPy 1.26.4, Torch 2.5.1 | D002, T07 | Two adapters were needed, for the removed `np.bool` and for Torch's version counter in the SAC update. Numerical equivalence to Torch 1.3.1 is unverified. |
| Validation rollouts complete the full horizon instead of stopping at a terminal flag | T08 | Keeps all validation lengths equal so the D006 length filter is a no-op. |
| Finite negative simulator glucose retained and scored on raw values | T08, T09, T10 | 1,917 traces across the T11 evaluation and 10 on RL-MA child#002. These are simulator artifacts, counted as failures rather than discarded, which raises our RL failure rates. |
| Supplemental training seeds for adolescent#002 in T09 and T10 | D009 exceptions | Changes that patient's trajectory after the interruption; recorded as one repeat, not a second sample. |
| child#003 T11 fine-tuning moved from a Colab T4 to a local RTX 4070 at epoch 22 | T11 continuation | The numerical trajectory may differ after the boundary. |
| Statistical tests pool rollouts across patients | T10, T12 | Ignores within-patient dependence and the matched design, so all p-values are nominal. This is the paper's own procedure. |

## 6. Reproducing the figures

```sh
uv run --locked --env-file .env python -m scripts.make_figures
```

Writes `fig2_risk_no_ma.png`, `fig3_risk_ma.png`, `fig5a_training_curve.png`,
`fig5b_selection_failures.png` and `fig6_transfer_progress.png` to `figures/`.
Existing files are preserved; pass `--output-dir` for a new run. Panels and
the Figure 5a patient are configured in [figures.yaml](../config/figures.yaml).
Figure 1 is produced separately by `scripts/plot_risk.py`.
