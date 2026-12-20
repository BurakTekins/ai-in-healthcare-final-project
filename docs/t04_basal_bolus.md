# T04 basal-bolus baseline

## Use

`src/controllers/basal_bolus.py` wraps the released `ManualBBController`
from `bgp/simglucose/controller/basal_bolus_ctrller.py` with the arguments
of `bgp/manual_bb.py` (D004). Settings are in `config/controllers.yaml`; the
five-minute sample rate is shared with `config/env.yaml`.

```python
from src.controllers.basal_bolus import BasalBolusController
from src.env import BGEnv
from src.meals import meal_scenario

env = BGEnv("adult#001", seed, meal_generator=meal_scenario("adult#001", seed),
            announce_meals=True)
env.set_reward_mode("evaluation")
obs, info = env.reset()

controller = BasalBolusController()
controller.reset(info["patient_params"])
obs, reward, terminated, truncated, info = env.step(controller.act(obs, info))
```

**The environment must be built with `announce_meals=True`.** This baseline
is a meal-announcement method: with announcements disabled the shared
contract reports zero carbohydrates at every step and the controller silently
degenerates to basal-only insulin. T06 is responsible for setting the flag
for `bb`, `pid_ma` and `rl_ma`.

`act` must be called exactly once per step, because the released cooldown
counter advances on every call.

## Policy

Per five-minute step the controller delivers

```
dose = max(0, basal * 5 + meal_bolus(announced_carbs, cgm))
```

where `meal_bolus` is the released calculation and is zero when nothing is
announced:

| Term | Value | Condition |
| --- | --- | --- |
| Meal bolus | `carbs / CR` | Carbohydrates announced |
| Correction | `(cgm - 140) / CF` | CGM above 140 and the cooldown has elapsed |
| Low-limit reduction | `-(140 - cgm) / CF` | CGM below 140 |

`basal` is the released `ideal_basal = BW * u2ss / 6000` in U/min, taken from
`patient_params`. `CR` and `CF` come from `Quest2.csv`, also through
`patient_params`. The target and the low limit are both 140 mg/dL and the
cooldown is 180 minutes, as in `bgp/manual_bb.py`.

The released counter starts at infinity, so the first announced meal above
target is always corrected. It resets only on the step where a correction is
actually applied and then advances by five minutes per call, so the next
correction becomes possible 185 minutes later. Unit tests pin that boundary.

`meal_bolus(carbs, glucose)` is the reusable part required by T05 and T10.
It returns the **signed** bolus in units for one step: the low-limit
reduction can make it negative. Callers add it to their own basal or PID
action and clamp the total at zero, as the released code does.

## Deviations from the released code

| Item | Released | Here | Reason |
| --- | --- | --- | --- |
| Carbohydrate estimation error | `carb_error_std = 0.2` in `bgp/manual_bb.py` | Disabled | The paper's policy in section 3.4.1 has no estimation error, and the RL launcher `bgp/rlkit_run.py` sets `carb_error_std = 0` |
| Missed meals | `carb_miss_prob = 0.05` in `bgp/manual_bb.py` | Disabled | As above; `bgp/rlkit_run.py` sets `carb_miss_prob = 0` |
| Announcement timing | The script boluses from the carbohydrates consumed in the previous step | The bolus uses the announcement for the step about to be taken | The paper's `π(st)` doses for the current carbohydrate input `ct`, and the project's shared interface provides `meal_carbs_announced` for this purpose |
| Negative dose | The pump clamps a negative total to `min_bolus = 0` | The controller clamps the total at zero | The shared contract requires a nonnegative dose and `BGEnv.step` rejects negatives; delivered insulin is unchanged because `min_bolus` is 0 |

No upstream file was modified and no formula, parameter or threshold was
changed. See the T04 entry in [decisions.md](decisions.md).

Note for T10: the environment's own `residual_bolus` branch in
`bgp/simglucose/envs/simglucose_gym_env.py` is a second released
implementation of the same bolus. It restarts the cooldown at every meal
rather than only when a correction is applied, and it gates the low-limit
reduction behind the cooldown. T10 must record which implementation it uses.

## Checks

`tests/test_basal_bolus.py` covers the D004 parameters for all 30 patients,
basal-only delivery without meals, the carbohydrate ratio, the correction
factor, the cooldown boundary, the low-limit reduction, the nonnegative
dose, the reusable bolus, reset behavior, invalid inputs, and agreement with
the released controller over a seeded simulated day.

```sh
uv run --locked --env-file .env python -m pytest -q tests/test_basal_bolus.py
```

## Smoke check

Not an experimental result. The full test protocol for all 30 patients runs
through T06, which is not yet on `dev`, so the TASKS.md acceptance criteria
for this task are **not yet evaluated**.

Five ten-day rollouts per patient on three patients, using test seeds from
repeat 0 and the T02 generator, gave mean daily insulin close to each
patient's tabulated TDI (child#001 13.0 U against 17.5; adolescent#001 33.5 U
against 36.7; adult#001 51.8 U against 50.4), which confirms the dose
conversion. Mean Magni risk per rollout ranged from 1.2 to 1.8 on
adolescent#001, 9.8 to 16.5 on adult#001 and 20.1 to 25.1 on child#001, with
hypoglycemic time of 0%, 7-19% and 16-23% respectively. The spread across
these three patients is much wider than the paper's pooled medians of 8.34
risk and 2.60% hypoglycemia, and child#001 in particular shows heavy
hypoglycemia under this open-loop rule. Whether the 30-patient median meets
the acceptance criteria can only be decided by the full T06 evaluation.
