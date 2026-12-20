# Technical and scientific decisions

Use approved decisions for implementation. Before writing a dependent test, resolve any pending question with the team. Record the date, owner, options, rationale, evidence and deviations. Preserve superseded decisions by ID. Human owners have not yet been assigned.

## D001 — Reuse the authors' implementation

Approved 2026-12-18 · T00–T11

Use [RL4BG at c9e2189](https://github.com/MLD3/RL4BG/tree/c9e2189d44566d195bacb2e2d3b6d3a9aed1faed) directly to replicate [Fox et al.](https://proceedings.mlr.press/v126/fox20a/fox20a.pdf). Reuse preserves implementation details that an independent rewrite might miss. Keep the checkout unchanged, cite it, and document adapters. Preserve the replication results before the separate T16 extension. Report both outcomes even if neither improves on the comparator.

## D002 — Environment and simulator

Approved approach 2026-12-18 · T00, T01

Use uv and rebuild the dependency list around the imported modules. The original environment includes NumPy 1.18.1 and PyTorch 1.3.1 and failed dependency preparation on Python 3.12. Use the project's [uv manifest](../pyproject.toml) and [lockfile](../uv.lock) and Python 3.12 CPU setup as the initial compatibility target. Use the bundled `bgp/simglucose` simulator and `bgp/rlkit`. A standalone PyPI simulator may differ. Validate any change against the pinned source before running experiments.

## Implementation details from D001

Recorded 2026-12-18. Paths below refer to the pinned checkout. These are simulator settings for this course project.

| ID | Tasks | Behavior and evidence |
| --- | --- | --- |
| D003 | T01, T07 | The RL launcher uses basal scaling 43.2 and bias 0. The environment scales once and the pump bounds delivery. Preserve the U/min rate internally. Convert once at the project's five-minute dose boundary. See `bgp/rlkit_run.py`, `bgp/simglucose/envs/simglucose_gym_env.py` and `bgp/simglucose/actuator/pump.py`. |
| D004 | T04, T10 | Use the 140 mg/dL target, patient CR and CF from Quest2.csv and the 180-minute cooldown in `bgp/manual_bb.py`. Preserve the controller's correction logic. |
| D005 | T05 | In `bgp/rl/pid.py`, error is setpoint minus CGM. The integral accumulates error and the derivative uses signed error differences. Both integral and previous error start at zero. Preserve gain signs. The paper summary alone does not specify this implementation accurately. |
| D008 | T08 | Use 5,760 training steps and 2,880 validation steps per epoch. Count steps across training resets. Disable debug overrides in `bgp/rlkit_run.py`. |

## D011 — Risk and aggregation

Approved 2026-12-18 · T01, T03, T06, T08, T12

Use c0 = 3.5506 from `bgp/simglucose/analysis/risk.py` and `bgp/rl/reward_functions.py` for consistency with the released implementation. The paper prints 3.35506 on page 6. Report this discrepancy. Clamp BG to at least 1 for the logarithm only. Preserve raw BG for failures. Follow page 10 for risk aggregation. Compute the arithmetic mean of step risks within each ten-day rollout, then report the median and IQR across rollout means. Do not include reward penalties in this metric.

## D012 — Training and test horizons

Recorded 2026-12-18 · T01, T06, T08, T11

The environment flags BG below 10 or above 1,000 mg/dL. Standard training subtracts 100,000 from the terminal reward and resets. The test loop in `bgp/rl/rlkit_platform.py` calls step for the entire horizon without breaking on that flag. Preserve the full test trajectory and classify failure using raw minimum BG below 5 mg/dL. Keep transfer reward adjustments separate.

## D006 — Checkpoint selection

Approved 2026-12-18 · T08, T09

Use the released `get_best_itr` in `bgp/rl/rlkit_platform.py` as the primary selector. Keep the longest validation runs, then require minimum BG of at least 30 mg/dL. If none qualify, use 90% of the highest observed minimum among those runs. Maximize mean validation return among the survivors. Record the effective threshold and whether fallback occurred. This preserves the released behavior, which differs from the paper's strict 30–1,000 mg/dL description. Retain the paper comparison in E4.

## D007 — Meal generator

Approved 2026-12-18 · T02

Keep the bundled `harris_benedict` function in `bgp/simglucose/simulation/scenario_gen.py` unchanged for comparability. It uses weight bands for children and adolescents and assumes age 45 and height 177 cm for adults. Disclose the paper's reported age issue. Whether the released code reproduces that exact error remains unverified.

## D009 — Seed allocation

Approved 2026-12-18 · T00, T06, T08–T11, T16

Reserve inclusive ranges 0–999,999 for training, 1,000,000–1,999,999 for validation and 2,000,000–2,999,999 for testing. Preserve the launcher offsets. Allocate disjoint blocks for independent repeats and patients, accounting for resets and rollout indices. Adjacent base seeds plus a rollout index can otherwise reuse scenarios. Record the mapping in `config/seeds.yaml`. Pair test scenarios across methods and the extension for each patient and repeat. Start with one training seed and use three if compute permits.

## D010 — Core patients and transfer sources

Approved 2026-12-18 · T00, T09–T11, T12, T16

| Group | RL-Scratch transfer source | Comparison targets |
| --- | --- | --- |
| Child | child#001 | child#002, child#003 |
| Adolescent | adolescent#001 | adolescent#002, adolescent#003 |
| Adult | adult#001 | adult#002, adult#003 |

Train RL-Scratch on all nine. Use each source only for transfer within its age group and exclude sources from the six-target comparison. This keeps transfer sources distinct from targets and includes the difficult adolescent#002 case. Evaluate BB, PID and PID-MA on all 30 patients. Compare RL-Scratch, RL-MA and RL-Trans on the six targets. Use the same six targets for the RL-Scratch extension.

## D013 — Increase meal carbohydrates by 20% at evaluation

Approved 2026-12-18 · T16 · Owner unassigned

This replaces the earlier D013 proposal on missed meal announcements. We chose a single input change so the team can measure how a trained policy responds to higher carbohydrate intake without retraining.

For each of the six D010 targets, evaluate the same frozen T09 RL-Scratch checkpoint under two conditions. Use the original meal schedule as the baseline. In the second condition, multiply the carbohydrate grams of each generated meal or snack by 1.20 exactly once before the simulator consumes it. A 50 g meal becomes 60 g. Keep skipped meals absent.

Pair runs by patient, checkpoint and test seed. Keep meal times, sensor noise seeds, initial conditions and rollout duration identical. Do not change training, validation, model weights or controller settings. Store the new results separately.

Report mean glucose (mg/dL), time in range (70–180 mg/dL), time above range (>180 mg/dL) and mean Magni risk per rollout (D011). Calculate changes as increased minus baseline. Express changes in time percentages in percentage points.
