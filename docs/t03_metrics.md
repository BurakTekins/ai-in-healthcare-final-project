# T03 risk function and metrics

## Use

`src/metrics.py` is the single implementation of the Magni risk and the
evaluation metrics. Thresholds are in `config/metrics.yaml`.

```python
from src.metrics import aggregate_metrics, magni_risk, rollout_metrics

risk = magni_risk(bg)                 # one value per reading
summary = rollout_metrics(bg)         # one rollout
table_row = aggregate_metrics(rows)   # across rollouts
```

Callers pass true glucose from `info['bg']`, not CGM, and only the readings
belonging to the evaluated horizon. Reward penalties and the transfer bias are
never part of these metrics (D011).

## Definitions

`rollout_metrics` returns exactly the T06 summary columns:

| Field | Meaning |
| --- | --- |
| `mean_risk` | Arithmetic mean of the step risks (D011) |
| `pct_eu` | Percent of readings in the inclusive 70-180 mg/dL band |
| `pct_hypo` | Percent below 70 mg/dL |
| `pct_hyper` | Percent above 180 mg/dL |
| `min_bg` | Minimum raw reading, in mg/dL |
| `failure` | True when `min_bg` is below 5 mg/dL (D012) |

Percentages are 0-100 and sum to 100. Exactly 70 and exactly 180 count as
euglycemic; exactly 5 mg/dL is not a catastrophic failure.

`aggregate_metrics` takes those rows and returns `rollouts`, `median_risk`,
`risk_q1`, `risk_q3` (the 25th and 75th percentiles of the rollout means),
`mean_pct_eu`, `mean_pct_hypo`, `mean_pct_hyper`, `min_bg` and `failure_rate`
in percent. Risk is summarized by median and IQR, percentages by their mean,
as on page 10 of the paper.

Risk is always computed per step and then averaged. The risk of the mean
glucose is a different, smaller number, because the function is convex.

## Risk function

The released coefficients are c0 = 3.5506, c1 = 0.8353 and c2 = 3.7932, with
the logarithm input clamped to at least 1 mg/dL. The clamp applies only inside
the logarithm; `min_bg` and `failure` use the raw readings, so a 0.1 mg/dL
reading is still reported as a failure.

| Glucose (mg/dL) | 5 | 10 | 40 | 70 | 100 | 180 | 250 | 400 | 600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Risk | 669.9 | 402.2 | 84.3 | 25.0 | 5.7 | 3.5 | 17.6 | 56.3 | 106.5 |

Risk is minimal near 138.9 mg/dL and rises far more steeply below the
euglycemic range than above it, which is why hypoglycemia dominates the metric.
The paper's anchor points hold: risk(70) = 25.005 and risk(280) = 24.994. See
the D011 coefficient evidence in [decisions.md](decisions.md).

![Magni risk function](../figures/fig1_magni_risk.png)

## Executed checks

`tests/test_metrics.py` passed with 32 tests: agreement with upstream and with
an independent formula across 0.5-1,000 mg/dL, the published anchor points,
band and failure boundaries, all-euglycemic, all-hypoglycemic, all-
hyperglycemic and failing rollouts, the clamp, per-step averaging, a hand
calculation of the aggregate, and rejection of empty, nonfinite, negative or
two-dimensional input.

A functional end-to-end check on two 288-step basal-only `BGEnv` rollouts for
adult#001 (test seeds 2,000,000 and 2,011,111, evaluation reward mode) gave
`mean_risk` identical to the negative mean environment reward in both cases.
This is a consistency check of the metric, not a replication experiment; no
controller was trained or evaluated.

## Reproduce

```sh
uv run --locked --env-file .env python -m pytest -q tests/test_metrics.py
uv run --locked --env-file .env python -m scripts.plot_risk
```

The script preserves existing outputs; pass `--output` and `--summary` for a
repeat run. Provenance is in `results/t03_risk.json`.
