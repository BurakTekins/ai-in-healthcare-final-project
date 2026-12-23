# T16: 20% more meal carbohydrates

T16 measures an evaluation-only input change under D013. It is separate
from replication tasks T01–T13 and requires no retraining. The user assigned
T16 to Arda for this branch; the historical task owner in TASKS.md is unchanged.

## Inputs and protocol

The committed `results/rl_scratch/checkpoint_plan.json` fixes the six D010
comparison targets, repeat 0 and their released D006 selections. Source
patients and final-epoch alternatives are excluded. Put the six exported
policies under `checkpoints/t09/` in the input checkout. Each file must match
the committed SHA256, patient, repeat and selected epoch. No untrained-policy
fallback is allowed. Preserve the original checkpoints and results.

The T06 configuration supplies 100 ten-day rollouts per patient. The T06
seed allocator supplies matched D009 scenario/sensor pairs. Both conditions
use the T06 CPU checkpoint loader, deterministic policy actions, BGEnv,
T02 meal generator and T06 raw CSV schema. Evaluation continues after every
training termination flag for the full requested horizon.

`ScaledMealScenario` copies the bundled scenario, forwards reseeding and
reset, and multiplies only the returned minute carbohydrate input. Baseline
uses 1.0; increased intake uses 1.20. The generator's existing Algorithm 1
factor remains untouched: D013 adds 20% to its actual generated output.
The daily plan, meal duration, skipped meals and RNG draw order are unchanged.
Nested scaling adapters are rejected. The implementation compares initial
observations, true glucose, CGM, patient parameters, simulation clock and
effective seeds. Completed pairs must have matching timestamps, positive
carbohydrate masks and consumed amounts in the 1.20 ratio.

## Commands

Use the README agent setup and locked CPU environment. A preview launches
no simulation and works even when model files are absent:

```sh
uv run --locked --env-file .env python -m scripts.t16_evaluate
uv run --locked --env-file .env python -m scripts.t16_evaluate --check-inputs
```

For an input checkout elsewhere, add `--store /path/to/input-checkout`.
Only checkpoint files and original raw evaluation data are read from that
checkout; the committed checkpoint plan and current code define the protocol.

After obtaining authorization for a full experiment:

```sh
uv run --locked --env-file .env python -m scripts.t16_evaluate \
  --run --workers 4 --output-dir results/t16
```

For an explicitly smaller functional check, add `--rollouts 1 --days 1`
and choose a different output directory. Such a run still covers all six
targets and must not be presented as the full protocol. No experiment,
including a smaller trained-policy run, was executed during implementation
because the local checkpoint directory is absent.

If a requested T09 raw baseline exists in the input checkout, the command
checks its T06 protocol, checkpoint digest, relevant source/configuration
hashes, full horizon and failure sidecars before copying it into the new
experiment. Missing raw baselines are simulated again with the same frozen
model and seeds. Incompatible existing baselines cause an error. To request
a new baseline explicitly, use `--no-reuse-baseline`. Original files are never
modified. Failed pairs retain partial traces and an error sidecar. Failed
batches retain `partial_pairs.csv` and a failed manifest, and publish no
complete comparison table.

## Outputs and interpretation

Each new output directory contains:

- `run.json`: revision, environment, upstream revision, source hashes,
  frozen checkpoint selections, budget, intervention and execution status.
- `paired_rollouts.csv`: every paired metric, increased-minus-baseline
  difference, D009 seeds, checkpoint hash, failures and negative sample counts.
- `comparison.csv` and `comparison.md`: per-patient baseline, increased
  intake and difference columns with units and aggregation labels.
- `time_in_range.png`: the six patients' mean time in 70–180 mg/dL.
- `glucose_example.png`: the first 24 hours of child#002, rollout 0,
  predetermined in `config/t16.yaml` and explicitly labelled as an example.
- Ignored `rollouts/`: frozen model copies, both raw conditions and
  per-pair audit records, checksums, timing and baseline provenance.

Mean glucose is calculated from raw true BG, not CGM. Time in range includes
70 and 180 mg/dL; time above range uses BG >180 mg/dL. Each rollout's risk
is the arithmetic mean of its D011 step risks. The patient table reports
the median of these rollout means, following D011. Glucose and percentages
use arithmetic means across rollouts. Table differences subtract these
patient summaries; paired differences are retained separately and are not
a difference of medians. Time differences are percentage points.

Finite negative simulator readings use the existing T08 D011 audit helper.
Raw glucose is retained for mean glucose and D012 failures; only the
logarithm argument is guarded inside the released risk formula. Negative
counts remain visible. Nonfinite samples or incomplete traces stop reporting.
These are simulator artifacts and constrain interpretation.

Between-patient effects must be described after execution. The policies are
patient-specific, baseline control differs and simulator dynamics differ;
this experiment alone does not establish which mechanism caused a difference.
Do not claim that an increase necessarily worsens every metric or every
patient. No significance test or additional scientific threshold is introduced.

To generate a missing report from completed saved pairs, use
`--report-only --output-dir PATH`. Existing report artifacts are preserved.
No simulated result, experimental effect, table or final figure is claimed
by the implementation tests; synthetic data are confined to temporary test
fixtures. The actual six-patient experiment and its observed interpretation
remain pending.
