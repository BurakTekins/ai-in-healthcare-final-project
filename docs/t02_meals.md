# T02 meal generator

## Use

`src/meals.py` provides `meal_scenario(patient_name, seed, time_std_hours=None)`.
It returns an unchanged bundled scenario configured with the patient's weight
and age group, Harris-Benedict amounts and the released five-minute duration.

- By default it returns RandomBalancedScenario, the six-slot generator. Passing
  it to BGEnv gives the same meals as `meal_generator=None`.
- With `time_std_hours`, it returns SemiRandomBalancedScenario: three
  constant-size meals whose times vary by that standard deviation (D014).

BGEnv replaces the scenario seed with its own environment seed. The same seed
gives different patients the same meal times with different sizes; D009 already
assigns patients separate seeds.

## Comparison with Algorithm 1

The bundled code at the pinned revision matches the published BMR formula, 45%
carbohydrate share, 1.2 factor, occurrence probabilities, slot windows, mean
times, timing deviations and 15% amount deviation. It differs as follows:

| Detail | Paper | Released code |
| --- | --- | --- |
| Share per main meal | 0.250, 0.295, 0.352 | 0.2500, 0.2955, 0.3523 |
| Share per snack | 0.035 | 0.0341 |
| Time resolution | 5 minutes | 1 minute |
| Delivery | One 5-minute entry | Spread evenly over 5 minutes |
| Negative amounts | Clamped to zero | Not clamped; needs a draw over 6 deviations below the mean |
| Overlapping meals | Later entry replaces an identical slot | Earlier meal takes precedence during overlap |

Upstream `reset()` first draws a plan with an older weight-based rule. The
Harris-Benedict plan replaces it at the first midnight query. The adapter starts
plans at midnight and BGEnv episodes also start at midnight, so the older rule
is never used there. Code that queries a scenario directly must start at
midnight.

## Daily carbohydrates

Seed 0, 1,000 simulated days per patient, in grams per day:

| Patient | Simulated mean | Expected | Difference | All slots eaten |
| --- | --- | --- | --- | --- |
| child#001 | 139.7 | 139.1 | +0.4% | 157.5 |
| adolescent#001 | 211.9 | 211.0 | +0.4% | 238.8 |
| adult#001 | 246.2 | 245.1 | +0.4% | 277.4 |

Expected includes skipped meals (D014). These are planned amounts; overlapping
meals can slightly reduce what the simulator consumes.

![Generated meal times and sizes](../figures/meal_distribution.png)

## Assumed ages (D007)

The code infers age and height from weight bands for children and adolescents
and uses age 45 and height 177 cm for every adult. Replacing only the assumed
age with the age in Quest2.csv, keeping the assumed height, shows this effect of
the released assumption on BMR:

| Group | Range across 10 patients |
| --- | --- |
| Child | -2.0% to +2.2% |
| Adolescent | 0.0% to +3.1% |
| Adult | -7.6% to +10.3% |

The largest values are adult#004 and adult#010 (+10.3%) and adult#009 (+10.2%).
The paper reports incorrect ages, particularly for adults, with at most a 10%
change in BMR. This pattern is consistent with the released code containing the
reported issue, but does not prove that the published runs used this exact
revision. Height assumptions cannot be checked because the patient tables do
not include height.

## Reproduce

```sh
uv run --locked --env-file .env python -m pytest -q tests/test_meals.py
uv run --locked --env-file .env python -m scripts.plot_meals
```

The script never overwrites outputs; pass `--output` and `--summary` for a new
run. Settings are in `config/meals.yaml`. Provenance is in
`results/t02_meals.json`. No glucose simulation or training is involved.
