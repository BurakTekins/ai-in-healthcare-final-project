# Interrupted validation search

The first authorized T09 search was stopped during child#002 before
selecting any gains. The two scoring paths returned the same fields
in different orders. In this archive only, negative rows in rollouts.csv
place min_bg and failure before mean_risk rather than after pct_hyper.
Do not use this partial table. A fresh search with a fixed column order
is stored in results/t09_pid_validation.
