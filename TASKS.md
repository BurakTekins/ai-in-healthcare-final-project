# Project tasks

Work breakdown for replicating "Deep Reinforcement Learning for Closed-Loop Blood Glucose Control" (see [project.md](project.md)).

Each task is meant to be owned by one person. Owners and dates are left blank for the team to fill in. "Core" tasks are needed for the minimum replication; "Stretch" tasks are extras if time allows.

## Replication and extension

Follow [D001](docs/decisions.md). For T01–T11, reuse the authors' [RL4BG](https://github.com/MLD3/RL4BG) implementations wherever available. In the tasks below, “implement” includes integrating and validating existing code. Write only missing components and necessary adapters. Record changes to upstream behavior separately from the team's extension.

Resolve scientific questions before writing tests that rely on them. Treat reported paper outcomes as comparison targets. A measured discrepancy does not invalidate a correctly executed task. The file paths below describe project adapters around the pinned code.

## Dependency overview

```
T00 Setup & decisions
 ├── T01 Simulator environment ──┐
 ├── T02 Meal generator ─────────┤
 └── T03 Risk & metrics ─────────┤
                                 ├── T04 Basal-bolus baseline ──┐
                                 ├── T05 PID & PID-MA ──────────┤
                                 └── T06 Evaluation harness ────┤
                                                                │
T01 + T03 ── T07 SAC-GRU agent ── T08 Training & checkpoint selection
                                         │
                     ┌───────────────────┼──────────────────┐
             T09 RL-Scratch        T10 RL-MA (needs T04/T05)  │
                     └──── T11 RL-Trans (needs T09) ─────────┘
                                         │
              T12 Statistics & tables (needs T06 + results of T04, T05, T09–T11)
                                         │
              T13 Figures & comparison with the paper
                                         │
                     T16 Extension ── T14 Report ── T15 Presentation

Stretch: S1 RL-Oracle, S2 full scale, S3 meal-timing analysis, S4 ablations
```

**What can run in parallel:** after T00, tasks T01, T02 and T03 can start at the same time. T04, T05 and T06 can be done by three people at once. T07 can start as soon as T01's interface is agreed, before T01 is finished, by coding against the interface below.

## Shared interfaces (agree in T00, everyone codes against these)

These keep the tasks independent. Changing them needs the whole team's agreement.

- **Environment** (`T01`): `env = BGEnv(patient_name, seed, meal_generator, announce_meals=False, oracle_state=False)`.
  `obs, info = env.reset()`; `obs, reward, terminated, truncated, info = env.step(insulin_units)`.
  `obs` = array of shape `(48, 2)`: last 4 hours of CGM (mg/dL) and insulin (units), oldest first. `info` contains at least `bg` (true glucose), `cgm`, `meal_carbs_announced` (0 if none or not announced), `time`, `patient_params` (basal, TDI, body weight).
- **Controller** (`T04`, `T05`, `T07`): any class with `reset(patient_params)` and `act(obs, info) -> insulin_units (float ≥ 0)`.
- **Rollout output** (`T06`): one CSV per rollout with columns `step, time, cgm, bg, insulin, carbs, reward`, plus one summary row per rollout in `results/<method>/<patient>/seed<k>/summary.csv` with `rollout_id, mean_risk, pct_eu, pct_hypo, pct_hyper, min_bg, failure`.
- **Seeds:** training seeds, validation seeds and test seeds come from three separate, fixed ranges defined in `config/seeds.yaml`, so they never overlap.
- **Decisions log:** every choice the paper leaves open goes in `docs/decisions.md` with the date, the options and the reason.

---

## T00: RL4BG compatibility, environment and decisions (Core)

- **Owner:** Arda
- **Branch:** `task/t00-setup`
- **Follow-up branch:** `fix/t00-seed-config`
- **Goal:** Everyone can install the project the same way, and open questions about the paper are listed and assigned.
- **Depends on:** nothing.
- **What to do:**
  1. Create the folder structure: `src/` (package), `config/`, `scripts/`, `results/`, `figures/`, `docs/`, `tests/`.
  2. Follow [README.md](README.md) to sync the locked uv environment. Check the bundled simulator, PID and SAC-GRU imports and document compatibility gaps.
  3. Record the RL4BG revision and map the existing modules to T01–T11. Identify missing components and document any adaptations in `docs/decisions.md`.
  4. Assign owners to the remaining questions in [decisions.md](docs/decisions.md) and resolve prerequisites before each dependent task.
  5. Encode the D009 ranges and repeat blocks in `config/seeds.yaml`. Create the shared interface stubs in `src/env.py` and `src/controllers/base.py`.
  6. Record the six targets and three transfer sources from D010 in `config/patients.yaml`.
- **Expected outputs:** repo skeleton, `pyproject.toml`, `uv.lock`, exported `requirements.txt`, `.env.example`, setup README, decisions, seeds, patients and interface stubs.
- **Success criteria:**
  - A teammate on a different machine completes the README setup and smoke check.
  - `docs/decisions.md` lists every open question above with an owner.
  - The interface stubs exist and the team has agreed on them.

## T01: Simulator environment wrapper (Core)

- **Owner:** Arda
- **Branch:** `task/t01-simulator-env`
- **Follow-up branch:** `fix/t01-env-validation`
- **Goal:** A gym-style environment that matches the paper's setup.
- **Depends on:** T00. Uses T02's meal generator (can start with a fixed simple meal plan and swap it in later).
- **What to do:**
  1. Adapt the bundled DeepSACT1DEnv for all 30 simulated patients using its CGM, pump and five-minute steps. Preserve the upstream raw observation for policy inference.
  2. Convert the flat channel-major history to the shared (48, 2) layout by reshaping to (2, 48) and transposing. Preserve history initialization. Convert rate and dose exactly once at the boundary (D003).
  3. Use negative Magni risk (D011). Standard training subtracts 100,000 at termination below 10 or above 1,000 mg/dL. Keep test horizons and transfer rewards separate (D012).
  4. Expose `patient_params` (basal rate, TDI, body weight, age group) for baselines and action scaling.
  5. Optional flags: `announce_meals` (put announced carbs in `info`), `oracle_state` (return the 13-dimensional true state instead of the CGM history, for S1).
  6. Make the environment fully reproducible from its seed (meals, sensor noise).
- **Expected outputs:** `src/env.py`, unit tests in `tests/test_env.py`, a short notebook or script that plots one day of glucose for one patient with zero insulin and with basal-only insulin.
- **Success criteria:**
  - Same seed gives the identical trajectory twice; different seeds give different meals and noise.
  - With basal-only insulin and no meals, an adult's glucose stays roughly stable for 24 hours.
  - With zero insulin, glucose rises and the episode terminates above 1,000 mg/dL (or stays very high); with a huge dose, it terminates below 10 mg/dL.
  - Observation shape is `(48, 2)` and the reward matches `-risk(bg)` from T03 on test values.

## T02: Validate the bundled stochastic meal generator (Core)

- **Owner:** Shervin
- **Branch:** `task/t02-meal-generator`
- **Goal:** Reproduce the paper's meal generator (appendix, Algorithm 1).
- **Depends on:** T00.
- **What to do:**
  1. Compare the bundled RandomBalancedScenario against Algorithm 1: daily calories from the Harris-Benedict BMR using each patient's body weight, age and sex/assumed values; 45% of calories as carbohydrate; six meal slots (breakfast, lunch, dinner, three snacks) with random occurrence, timing and amount, using the paper's distributions.
  2. Preserve the bundled age and height assumptions and document the uncertainty described in D007.
  3. Make it seedable and pluggable into T01's environment as a `simglucose` scenario.
  4. Add a "low variability" option (smaller timing standard deviation) for S3.
- **Expected outputs:** `src/meals.py`, `tests/test_meals.py`, a figure `figures/meal_distribution.png` showing meal times and carb amounts over 1,000 simulated days for one child, one adolescent and one adult.
- **Success criteria:**
  - Mean daily carbs per patient are within 5% of the value computed by hand from the BMR formula for at least 3 checked patients.
  - Meal times fall inside each slot's window as described in Algorithm 1.
  - Same seed gives the same meals.

## T03: Risk function and metrics library (Core)

- **Owner:** Shervin
- **Branch:** `task/t03-risk-metrics`
- **Goal:** One shared, tested implementation of the Magni risk and all evaluation metrics.
- **Depends on:** T00.
- **What to do:**
  1. Reuse `magni_risk_index` with `c0 = 3.5506`, `c1 = 0.8353`, `c2 = 3.7932` and log input clamped to at least 1 (D011).
  2. Compute per-rollout metrics: arithmetic mean of step risks, % time euglycemic (70–180), hypoglycemic (< 70), hyperglycemic (> 180), minimum glucose, catastrophic failure (min < 5 mg/dL).
  3. Aggregate rollout means using their median and IQR, mean percentages, failure rate.
  4. Plot the risk function (paper Figure 1).
- **Expected outputs:** `src/metrics.py`, `tests/test_metrics.py`, `figures/fig1_magni_risk.png`.
- **Success criteria:**
  - Verify risk against upstream values over the glucose range and document the paper coefficient discrepancy. Preserve raw readings for failure detection.
  - Tests cover edge cases (all values in range, all hypoglycemic, a failure).
  - Our Figure 1 looks like the paper's Figure 1.

## T04: Basal-bolus baseline (Core)

- **Owner:** Shervin
- **Branch:** `task/t04-basal-bolus`
- **Goal:** The standard clinical controller used as the main meal-announcement baseline.
- **Depends on:** T01, T03 (interfaces only), T06 to run the full evaluation.
- **What to do:**
  1. Adapt ManualBBController using the patient parameters in Quest2.csv and the released correction and cooldown logic (D004).
  2. Verify the 140 mg/dL target and 180-minute cooldown against `bgp/manual_bb.py`.
  3. Also expose the meal-bolus part on its own, because PID-MA (T05) and RL-MA (T10) reuse it.
  4. Run the full test protocol on all 30 patients through T06.
- **Expected outputs:** `src/controllers/basal_bolus.py`, results in `results/bb/`, a short note with any deviations.
- **Success criteria:**
  - Median risk over all 30 patients is within about 20% of the paper's 8.34; hypoglycemic time is in the same range as the paper's 2.60%.
  - The meal-bolus function is used unchanged by T05 and T10.

## T05: PID and PID-MA baselines with per-patient tuning (Core)

- **Owner:** Arda
- **Branch:** `task/t05-pid-controllers`
- **Goal:** The no-announcement baseline (PID) and the announcement baseline (PID-MA).
- **Depends on:** T01, T03, T04 (meal bolus for PID-MA), T06 for evaluation.
- **What to do:**
  1. Adapt `bgp/rl/pid.py` using signed error differences and cumulative error (D005). Validate initial state, reset and gain signs.
  2. Implement grid search with exponential refinement over `k_P, k_I, k_D` per patient, minimizing median risk on **validation** seeds only.
  3. Implement PID-MA: BB meal boluses at announced meals plus PID between meals; tune its gains the same way.
  4. Compare our tuned gains with the paper's Tables 4 and 5.
  5. Run the full test protocol for all 30 patients.
- **Expected outputs:** `src/controllers/pid.py`, `scripts/tune_pid.py`, `results/pid_gains.csv`, `results/pid/`, `results/pid_ma/`.
- **Success criteria:**
  - Tuning uses no test seeds (checked in code review).
  - PID median risk over 30 patients within about 20% of 8.86; PID-MA within about 20% of 8.31.
  - PID-MA has lower hyperglycemic time than PID, as in the paper.

## T06: Evaluation harness (Core)

- **Owner:** Arda
- **Branch:** `task/t06-evaluation-harness`
- **Goal:** One script that evaluates any controller with the paper's test protocol and stores results in the agreed format.
- **Depends on:** T01, T02, T03.
- **What to do:**
  1. `scripts/evaluate.py --method <name> --patient <name> --seed <k> --rollouts 100 --days 10` runs a controller on test seeds and writes the per-rollout CSVs and summary.
  2. Run independent rollouts in parallel across CPU cores. Complete all 2,880 test steps per ten-day rollout even if the training termination flag is raised (D012).
  3. Load RL checkpoints from T08 as well as baseline controllers.
  4. Record wall-clock time per rollout.
- **Expected outputs:** `scripts/evaluate.py`, `src/evaluation.py`, a README section with usage, results from a smoke test.
- **Success criteria:**
  - Running the same evaluation twice gives identical summary files.
  - It only ever uses seeds from the test range in `config/seeds.yaml`.
  - A full 30-patient BB evaluation (3 repeats × 100 ten-day rollouts per patient) completes, and its time is recorded so the team can plan.

## T07: Integrate the released SAC-GRU agent (Core)

- **Owner:** Emirhan Kara
- **Branch:** `task/t07-sac-gru`
- **Goal:** The paper's RL agent.
- **Depends on:** T00 interfaces, T01 (for testing), T03.
- **What to do:**
  1. Integrate RL4BG SoftActorCritic, GRUTanhGaussianPolicy and SimpleGRUQ as wired in `bgp/rl/rlkit_platform.py`. Verify automatic entropy tuning, one Q network, a value network and two GRU layers of hidden size 128.
  2. Huber loss for TD error; Adam, learning rate 3e-4; γ = 0.99; batch 256; replay buffer 1e6.
  3. Preserve policy squashing, basal scaling and pump limits (D003). Never apply scaling twice.
  4. Deterministic (mean) action at evaluation.
  5. Write a controller wrapper so a trained agent plugs into T06.
- **Expected outputs:** `src/agents/sac_gru.py`, `src/agents/replay_buffer.py`, tests, a short note on any deviation from the paper.
- **Success criteria:**
  - Unit tests pass: network output shapes, action always ≥ 0, action ≤ `ω_b`.
  - Verify a forward pass and a training update on a simulator batch with finite losses.
  - On one adult patient, a short training run (a few epochs) reduces validation risk compared with epoch 0.

## T08: Adapt training and checkpoint selection (Core)

- **Owner:** Emirhan Kara
- **Branch:** `task/t08-training-checkpoints`
- **Goal:** A reliable script to train one agent on one patient, validate every epoch and pick the checkpoint like the paper.
- **Depends on:** T01, T02, T03, T07.
- **What to do:**
  1. Adapt the training loop in `bgp/rl/rlkit_platform.py`. Disable the upstream debug overrides. `scripts/train.py --method rl_scratch --patient <name> --seed <k> --epochs 300`; one epoch = 20 simulated training days; 10-day validation run after each epoch on validation seeds.
  2. Save each checkpoint with validation length, mean return, risk and minimum and maximum glucose.
  3. Use the released selector (D006) as primary. Record fallback use and the selected epoch. For E4 also record the final epoch, minimum validation risk and minimum risk within the paper’s 30–1,000 mg/dL band. Report when no epoch satisfies the strict band.
  4. Support resuming after a crash.
  5. **Timing test:** time a full run on one patient and report the expected total compute for the core scope, so the team can confirm or cut scope early.
- **Expected outputs:** `scripts/train.py`, `src/training.py`, training logs, `docs/compute_estimate.md`, Figure 5a (training and validation curves for one patient).
- **Success criteria:**
  - A run can be stopped and resumed and gives the same result as an uninterrupted run with the same seed (or the difference is documented).
  - The timing estimate is written within the first week of RL work.
  - Save all selection outcomes for T12 and T13. Label the released selector separately from the strict paper rule.

## T09: RL-Scratch experiments (Core)

- **Owner:** Emirhan Kara
- **Goal:** Train and evaluate RL-Scratch on the core patients.
- **Depends on:** T06, T08.
- **What to do:**
  1. Train RL-Scratch on the six targets and three transfer sources in D010 with the seed policy in D009. Save the three source models for T11.
  2. Evaluate the selected checkpoint with the full test protocol through T06.
  3. Evaluate the selected checkpoints on matched test scenarios for the six targets. Preserve the Figure 5b comparison.
  4. Keep failed and unstable runs in the results; do not drop them.
- **Expected outputs:** checkpoints, `results/rl_scratch/`, a run log listing every run, its seed and its status.
- **Success criteria:**
  - Every core patient has at least one completed, evaluated run.
  - On the core patients, RL-Scratch has lower median risk than PID evaluated on the same patients and test seeds (direction as in the paper).
  - Failure rate with the full selection rule is lower than with final-epoch selection.

## T10: RL with meal announcements (RL-MA) (Core)

- **Owner:** Emirhan Kara
- **Goal:** Train and evaluate RL-MA, the paper's best practical method.
- **Depends on:** T04 (meal bolus), T08, T06.
- **What to do:**
  1. Combine the RL agent with automatic meal boluses from BB / PID-MA at announced meals, as in the paper (record which one and how they are combined).
  2. Train on the 6 core patients, same seeds and epochs as T09.
  3. Evaluate with the full test protocol.
- **Expected outputs:** `src/controllers/rl_ma.py` (or a flag in the training script), `results/rl_ma/`.
- **Success criteria:**
  - On the core patients, RL-MA has lower median risk than BB and PID-MA on the same test seeds.
  - RL-MA's hypoglycemic time is lower than BB's.

## T11: Transfer learning (RL-Trans) (Core)

- **Owner:** Emirhan Kara
- **Goal:** Test whether a model trained on one patient can be fine-tuned quickly and safely for another.
- **Depends on:** T09 (source models), T08, T06.
- **What to do:**
  1. Use the D010 #001 source model for the #002 and #003 targets in the same age group.
  2. Fine-tune on each target patient for 50 epochs with the fine-tuning reward (no termination penalty, +100 added to every reward).
  3. Evaluate at several points during fine-tuning (for example 0, 5, 10, 25, 50 epochs) and at the selected checkpoint.
  4. Record failure rate and risk vs fine-tuning epochs (for Figure 6).
- **Expected outputs:** `results/rl_trans/`, `results/rl_trans_by_epoch.csv`.
- **Success criteria:**
  - Fine-tuned models reach median risk close to RL-Scratch (team sets the tolerance, for example within 15%).
  - Failure rate early in fine-tuning is lower than RL-Scratch at the same number of patient-specific epochs, as in the paper.

## T12: Statistics and results tables (Core)

- **Owner:** Shervin
- **Goal:** Turn all results into the paper-style tables with significance tests.
- **Depends on:** T06 and results from T04, T05, T09, T10, T11.
- **What to do:**
  1. Load all summary files and build our Table 1: median of rollout mean risks (IQR), % eu/hypo/hyper, failure rate per method.
  2. Build two versions: all 30 patients (baselines only) and the core patient subset (all methods), so every RL comparison is like-for-like.
  3. Run Mood's median test for risk and percentages and the binomial test for failure rates, for the comparisons in project.md section 8.
  4. Add the paper's numbers next to ours, with the difference.
  5. Optionally build Table 2 (best seed per patient) if 3 seeds were run.
- **Expected outputs:** `scripts/make_tables.py`, `results/table1_ours.csv`, `results/table1_ours.md`, `results/stat_tests.csv`.
- **Success criteria:**
  - Tables regenerate from raw results with one command.
  - Every comparison listed in project.md section 8 has a test statistic and p-value.
  - Numbers in the tables match a hand-check on at least one patient.

## T13: Figures and comparison with the paper (Core)

- **Owner:** Shervin
- **Branch:** `task/t13-figures-comparison`
- **Goal:** Reproduce the key figures and write the agreement/disagreement analysis.
- **Depends on:** T12 (tables), T08/T09 (training logs), T11.
- **What to do:**
  1. Figures 2 and 3: per-patient risk distributions for non-MA and MA methods.
  2. Figure 5a and 5b: training curves for one patient; failure rate by checkpoint selection rule.
  3. Figure 6: share of test rollouts beating median PID vs patient-specific training epochs, for RL-Scratch and RL-Trans.
  4. Write `docs/comparison.md`: for each claim in project.md section 3, whether it replicated, by how much, and the likely reasons for differences.
  5. Give the overall verdict (successful, partial or unsuccessful) using the criteria in project.md section 8.
- **Expected outputs:** `scripts/make_figures.py`, figures in `figures/`, `docs/comparison.md`.
- **Success criteria:**
  - Every figure regenerates from saved results with one command, with labeled axes and units.
  - `docs/comparison.md` covers every claim and every deviation in `docs/decisions.md`.

## T14: Final report (Core)

- **Owner:** Arda
- **Goal:** The written report of the replication.
- **Depends on:** T13 and T16 (and drafts can start after T00).
- **What to do:**
  1. Sections: introduction and clinical motivation, the original paper, our methods (with every deviation), results (tables and figures), comparison with the paper, a separate extension analysis, limitations, conclusion.
  2. Include a reproducibility section: environment, versions, seeds, compute used, how to rerun.
  3. Follow the course's required format (to be confirmed by the team).
- **Expected outputs:** `docs/report.md` or the format the course asks for, with figures.
- **Success criteria:**
  - Every number in the report traces to a file in `results/`.
  - All deviations from the paper are stated with reasons.
  - Every team member has reviewed it.

## T15: Presentation (Core)

- **Owner:** Yekta
- **Branch:** `task/t15-presentation`
- **Goal:** A short presentation of the project.
- **Depends on:** T13, T14.
- **What to do:** Problem and motivation, the paper's method, what we replicated, our main table and 2–3 key figures, where we agree and differ, the extension and its measured effect, lessons learned.
- **Expected outputs:** slide deck in `docs/`.
- **Success criteria:** fits the course's time limit (to be confirmed), and each main claim has one slide with our result.

---

## T16: Evaluate a 20% increase in meal carbohydrates (Core)

- **Owner:** Arda
- **Tester:** Emirhan Kara (ran the code with the T09 checkpoints)
- **Branch:** `task/t16`
- **Goal:** Measure how the same trained RL-Scratch policy performs when meals contain 20% more carbohydrates.
- **Depends on:** T13, the T09 checkpoints, the T02 meal generator and the T06 evaluation harness.
- **What to do:**
  1. Use the six D010 targets and their frozen T09 checkpoints. Reuse matching baseline results where available.
  2. Follow [D013](docs/decisions.md). Apply a 1.20 multiplier to each generated carbohydrate amount during evaluation only. Verify that meal times and counts match the baseline and that no amount is scaled twice.
  3. Compare mean glucose, time in range, time above range and Magni risk for matched rollouts. Preserve the original results.
- **Expected outputs:** A table with baseline, increased intake and difference columns, a time-in-range bar chart and a glucose plot showing both conditions over the same 24 hours for one patient.
- **Success criteria:** Report the observed changes across all six patients. Label the single-day plot as an example and explain any differences between patients.

---

## Stretch tasks

### S1: RL-Oracle

- **Owner:**
- **Goal:** Upper bound with the true 13-dimensional simulator state.
- **Depends on:** T01 (`oracle_state=True`), T07, T08.
- **What to do:** Fully connected networks (2 hidden layers × 256, ReLU, BatchNorm) instead of GRUs; train and evaluate on the core patients.
- **Expected outputs:** `results/rl_oracle/`, a row in our Table 1.
- **Success criteria:** RL-Oracle has the lowest median risk of all methods on the core patients, as in the paper.

### S2: Full scale

- **Owner:**
- **Goal:** Run RL-Scratch, RL-MA and RL-Trans on all 30 patients with 3 seeds.
- **Depends on:** T09–T11 working, enough compute (from `docs/compute_estimate.md`).
- **Expected outputs:** full-population Table 1 and Table 2.
- **Success criteria:** our full Table 1 is directly comparable to the paper's, and the claims in project.md section 3 are checked on all 30 patients.

### S3: Meal-timing analysis

- **Owner:**
- **Goal:** Reproduce Figure 4: how fast RL gives insulin after meals, and how meal predictability affects performance.
- **Depends on:** T02 (low-variability option), T05, T09.
- **What to do:** Measure insulin delivered in the first hour after meals for PID, BB, PID-MA and RL-Scratch; rerun one adult with less variable meal timing and compare improvement for PID and RL-Scratch.
- **Expected outputs:** `figures/fig4a.png`, `figures/fig4b.png`, a short note.
- **Success criteria:** RL-Scratch delivers a larger share of post-meal insulin in the first hour than PID, as in the paper (54.7% vs 47.3–48.5%).

### S4: Ablations

- **Owner:**
- **Goal:** Check the paper's safety-related design choices.
- **Depends on:** T08, T09.
- **What to do:** On a few patients, train variants without the termination penalty, without the negative ("no insulin") action range, and without `ω_b` scaling.
- **Expected outputs:** `results/ablations/`, a small table.
- **Success criteria:** each removal increases failure rate or risk compared with the full method, in the direction the paper reports.
