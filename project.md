# Replicating "Deep Reinforcement Learning for Closed-Loop Blood Glucose Control"

AI in Healthcare final project.

## 1. What this project is

We replicate the main experiments of the paper **"Deep Reinforcement Learning for Closed-Loop Blood Glucose Control"** in a simulated type 1 diabetes setting. We rebuild the simulation environment, the clinical baseline controllers and the deep reinforcement learning (RL) agent. We then train and evaluate them with the paper's protocol and compare our numbers with the paper's.

The goal is a careful, honest replication. We report where our results agree with the paper, where they differ and why, and every place where we changed the setup (for example a smaller patient set because of compute).

### Paper

Ian Fox, Joyce Lee, Rodica Pop-Busui, Jenna Wiens. *Deep Reinforcement Learning for Closed-Loop Blood Glucose Control.* Proceedings of the 5th Machine Learning for Healthcare Conference (MLHC 2020), PMLR 126, 2020.

- Paper: https://proceedings.mlr.press/v126/fox20a/fox20a.pdf
- arXiv version: https://arxiv.org/abs/2009.09051
- Authors' public code: https://github.com/MLD3/RL4BG (the paper also gives https://gitlab.eecs.umich.edu/mld3/rl4bg)

### Why this paper

We also considered Komorowski et al. (2018), "The Artificial Intelligence Clinician learns optimal treatment strategies for sepsis in intensive care" (Nature Medicine). We chose the glucose paper because everything it needs is open: an open-source simulator, synthetic patients and public code. The sepsis paper needs credentialed MIMIC-III access, a second restricted ICU database and code that is only available on request.

## 2. Problem and clinical motivation

People with type 1 diabetes produce no insulin of their own and must dose insulin every day. Too little insulin leads to hyperglycemia (high blood glucose), which causes long-term damage to eyes, kidneys and nerves. Too much leads to hypoglycemia (low blood glucose), which can cause seizures, loss of consciousness and death within hours.

An artificial pancreas, or closed-loop system, links a continuous glucose monitor (CGM) to an insulin pump through a control algorithm. Current systems mostly use PID or model-predictive control and need the patient to announce meals and estimate carbohydrates, which is a large daily burden and a common source of error.

The paper asks whether a deep RL agent, trained per patient in a simulator, can control glucose better than standard methods, including without any meal announcements, and how to make such an agent safe and data-efficient.

## 3. Method summary (as described in the paper)

### Environment
- **Simulator:** UVA/Padova type 1 diabetes simulator, open-source Python version `simglucose` v0.2.1.
- **Patients:** 30 virtual patients: 10 children, 10 adolescents, 10 adults.
- **Time step:** 5 minutes.
- **Meals:** a stochastic meal generator (paper appendix, Algorithm 1). Daily calories come from the Harris-Benedict basal metabolic rate, 45% of calories are carbohydrate, and carbs are spread over six meal slots (breakfast, lunch, dinner and three snacks) with random occurrence, time and size.

### Decision problem
- Framed as a partially observable MDP. The true 13-dimensional simulator state is hidden.
- **Observation:** the last 4 hours (48 steps) of CGM readings and of the agent's own insulin doses.
- **Action:** an insulin dose each step. The network output passes through `tanh`; the negative part of the range means "no insulin", and the output is scaled per patient by `ω_b = 43.2 × basal rate`.
- **Reward:** negative Magni risk, `r_t = -risk(b_t)`, with `risk(b) = 10 · (c0 · (ln(b)^c1 − c2))^2`, `c0 = 3.35506`, `c1 = 0.8353`, `c2 = 3.7932`.
- **Termination:** episode ends with a penalty of −1e5 if glucose goes below 10 mg/dL or above 1,000 mg/dL.
- **Discount:** γ = 0.99.

### RL agent
- Soft Actor-Critic (SAC) with automatic entropy temperature tuning.
- Actor, critic and value networks: 2 GRU layers, hidden size 128, then a fully connected output layer.
- Huber loss for the temporal-difference error. At test time the agent uses the mean action.
- Adam optimizer, learning rate 3e-4, batch size 256, replay buffer of 1e6 transitions.
- Training: 300 epochs from scratch, each epoch 20 simulated days; 10-day validation run after each epoch.
- **Checkpoint selection:** drop epochs whose validation glucose leaves the safe range (the paper uses a 30 mg/dL lower bound), then keep the epoch with the lowest validation risk.

### Methods compared
| Name | What it is | Needs meal announcements |
|---|---|---|
| BB (basal-bolus) | Standard clinical rule: basal insulin plus meal bolus `carbs/CR` and a correction `(b − target)/CF`, with `CR = 500/TDI`, `CF = 1800/TDI`, correction only if no meal in the past 3 hours | Yes |
| PID | PID controller on glucose, gains grid-searched per patient to minimize risk | No |
| PID-MA | BB meal boluses plus PID control between meals | Yes |
| RL-Scratch | SAC agent trained from scratch per patient | No |
| RL-Trans | SAC agent pre-trained on one patient of the same age group, then fine-tuned 50 epochs on the target patient (fine-tuning reward: no termination penalty, +100 per step) | No |
| RL-MA | RL-Scratch plus the automatic meal boluses of BB / PID-MA | Yes |
| RL-Oracle | RL agent that sees the true simulator state (fully connected network, 2×256, ReLU, BatchNorm) | Not applicable (upper bound) |

### Evaluation protocol
- 3 training seeds per method and patient.
- Test: 100 independent 10-day rollouts per seed. Training, validation and test random seeds never overlap.
- Metrics: median Magni risk per 10-day rollout (with IQR), % time euglycemic (70–180 mg/dL), % time hypoglycemic (< 70 mg/dL), % time hyperglycemic (> 180 mg/dL), catastrophic failure rate (minimum glucose < 5 mg/dL).
- Statistics: Mood's median test for continuous metrics, binomial test for failure rates.

### Paper's headline results (Table 1, all 30 patients)
| Method | Median risk (IQR) | Eu % | Hypo % | Hyper % | Failure % |
|---|---|---|---|---|---|
| PID | 8.86 (6.8–14.3) | 71.68 | 1.98 | 24.71 | 0.12 |
| RL-Scratch | 6.50 (4.8–9.3) | 72.68 | 0.73 | 26.17 | 0.07 |
| RL-Trans | 6.83 (5.1–9.7) | 71.91 | 1.04 | 26.60 | 0.22 |
| BB | 8.34 (5.3–12.5) | 71.09 | 2.60 | 23.85 | 0.26 |
| PID-MA | 8.31 (4.7–10.4) | 76.54 | 3.23 | 18.74 | 0.00 |
| RL-MA | 4.24 (3.0–6.5) | 77.12 | 0.00 | 22.36 | 0.00 |
| RL-Oracle | 3.58 (1.9–5.4) | 78.78 | 0.00 | 21.22 | 0.01 |

Main claims we test:
1. RL-MA has clearly lower risk than BB and PID-MA and almost no hypoglycemia.
2. Without meal announcements, RL-Scratch beats PID.
3. RL-Trans gets close to RL-Scratch with far less patient-specific training, and is safe from the first epochs.
4. Safety choices matter: checkpoint selection with the glucose floor, the termination penalty and the "no insulin" part of the action range all reduce catastrophic failures (paper: 44.56% failures with final-epoch selection vs 0.07% with the full selection rule).

## 4. What exactly we replicate

### Experiments
| ID | Experiment | Paper reference | Scope |
|---|---|---|---|
| E1 | Baselines BB, PID, PID-MA on all patients | Table 1 rows, Tables 4–5 (PID gains) | Core |
| E2 | RL-Scratch vs PID (no meal announcements) | Table 1, Figure 2 | Core (patient subset) |
| E3 | RL-MA vs BB and PID-MA (with meal announcements) | Table 1, Figure 3 | Core (patient subset) |
| E4 | Checkpoint selection comparison (final epoch vs min risk vs min risk with 30 mg/dL floor) | Figure 5b | Core (uses E2 training logs) |
| E5 | RL-Trans: pre-train on one patient per age group, fine-tune on others; failure rate and risk vs fine-tuning epochs | Table 1, Figure 6 | Core (patient subset) |
| E6 | RL-Oracle with true simulator state | Table 1 | Stretch |
| E7 | Full scale: all 30 patients × 3 seeds for every RL method | Table 1, Table 2 | Stretch |
| E8 | Post-meal insulin timing and meal-predictability analysis | Figure 4a, 4b | Stretch |
| E9 | Ablations: no termination penalty, no negative action range, no `ω_b` scaling | Section 6 ablations | Stretch |

### Figures and tables we aim to produce
- Figure 1: Magni risk function (sanity check of our implementation).
- Our version of Table 1 for the methods and patients we ran, next to the paper's numbers.
- Figures 2 and 3: per-patient risk distributions for the non-MA and MA methods.
- Figure 5: training/validation curve for one patient, and failure rate by checkpoint selection rule.
- Figure 6 (core if time allows, otherwise stretch): share of test rollouts beating median PID vs number of patient-specific training epochs.

## 5. Scope

The paper does not report compute. One RL-Scratch run is 300 epochs × 20 days = 6,000 simulated days, about 1.7 million environment steps, and the paper runs this for 30 patients × 3 seeds × several methods. That is likely too heavy for a student team, so we propose the scope below. The team can adjust it once we have timed one training run (task T07).

**Core (must have)**
- Baselines BB, PID and PID-MA on all 30 patients, full test protocol (3,000 test days per patient). These are cheap to run.
- RL-Scratch, RL-MA and RL-Trans on a subset of **6 patients: 2 children, 2 adolescents, 2 adults**. Suggested: include adolescent#002, which the paper discusses as a hard case.
- At least 1 training seed per RL method and patient; 3 seeds if time allows.
- Full test protocol where possible: 100 × 10-day rollouts per seed. If evaluation time is a problem, we reduce the rollout count and say so.
- Metrics, statistical tests and figures listed above for everything we ran.

**Stretch (nice to have)**
- More patients, up to all 30, and 3 seeds everywhere.
- RL-Oracle.
- Meal-timing analysis and ablations (E8, E9).

**Allowed deviations** (each must be written down in the report with its reason): fewer patients, fewer seeds, fewer training epochs (only if a timing test shows 300 is not feasible), fewer test rollouts, a newer `simglucose` version if v0.2.1 does not install.

## 6. Data, simulator and tools

- **Data:** none from real patients. All data comes from the simulator, so there are no privacy or access issues.
- **Simulator:** `simglucose` v0.2.1 (available on PyPI; current version is 0.2.11). We pin v0.2.1 to match the paper and use its patient parameters, CGM sensor and insulin pump models.
- **Reference code:** the authors' repository (MLD3/RL4BG). We use it to resolve details the paper leaves open. Whether we build on it or reimplement and only compare against it is a team decision made in task T00, and the report states which.
- **Language and libraries:** Python 3, PyTorch, NumPy, pandas, SciPy (Mood's median test, binomial test), matplotlib.
- **Compute:** our own laptops, plus a GPU or cloud machine if available (to be confirmed by the team). RL training will dominate compute.

## 7. Expected deviations and risks

| Risk | Impact | What we do |
|---|---|---|
| Training is too slow for 300 epochs × many patients | Can't finish RL experiments | Time one run early (T07), cut patients/seeds before epochs, run patients in parallel |
| `simglucose` v0.2.1 doesn't install or behaves differently with current Python/NumPy | Simulator results differ | Use a matching Python version in a virtual environment; if not possible, use a newer version and report it |
| Paper leaves details open: exact action-squashing formula, BB target glucose, PID integral handling, safe band (30–1,000 vs "≥ 30") | Our agents/baselines differ from theirs | Check the reference code; otherwise pick the most reasonable choice, record it in `docs/decisions.md` |
| Meal generator: the paper notes an age-estimation error affecting many adults (up to ~10% BMR change) | Slightly different meal sizes | Decide whether to reproduce the error (for comparability) or fix it, and record the choice |
| RL training is unstable; some seeds fail | High failure rate, noisy results | Use the paper's checkpoint selection and termination penalty; report failed runs, don't hide them |
| Fewer patients than the paper | Our Table 1 isn't directly comparable to theirs | Compare baselines on the subset too, so every comparison is like-for-like; compare to the paper mainly on direction and ordering |

## 8. How we judge replication success

These thresholds are a proposal for the team to adjust.

1. **Environment and baselines are correct:** our BB, PID and PID-MA results on all 30 patients are within about 20% of the paper's median risk (8.34, 8.86, 8.31) and show the same ordering of hypo/hyper time.
2. **Main RL claims hold on our subset** (compared to baselines on the same patients and test seeds):
   - RL-MA has lower median risk than BB and PID-MA (Mood's median test, p < 0.05) and lower hypoglycemic time than BB.
   - RL-Scratch has lower median risk than PID.
   - RL-Trans reaches a risk close to RL-Scratch with far fewer patient-specific epochs, with a low failure rate early in fine-tuning.
3. **Safety finding holds:** final-epoch checkpoint selection gives a clearly higher failure rate than minimum-risk selection with the 30 mg/dL floor.
4. **Honest reporting:** every deviation, failed run and unresolved difference is listed in the report with a likely cause.

A replication counts as **successful** if 1 and at least two of the three parts of 2 hold, **partial** if only some do, and **unsuccessful** if the baselines or RL ordering cannot be reproduced. Any of these is a valid outcome if it is well explained.

## 9. Deliverables

- Code repository with environment, baselines, RL agent, training and evaluation scripts, and a README to reproduce our results.
- Results tables (CSV and Markdown) and figures.
- Final report and presentation.

The detailed work breakdown is in [TASKS.md](TASKS.md).
