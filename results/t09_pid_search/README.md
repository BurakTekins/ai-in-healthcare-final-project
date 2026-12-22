# Interrupted T05 attempts, excluded from T09

Six repeat-0 PID tuning jobs started on December 22 before the D015
deferral was checked. No job produced a selected gain set. These are
partial validation traces only. Never use them as a baseline or as
inputs to testing.

| Patients | Actual state |
| --- | --- |
| child#002, child#003, adolescent#002, adolescent#003 | Failed the T03 finite and nonnegative glucose check |
| adult#002, adult#003 | Stopped when the deferral was identified. The original process manifests still say running because the processes terminated before finalization. |

The matched comparison requires approved T05 selections in
`results/pid_gains.csv`. The retained files here are independent of
the RL training, validation selections and test simulations.
