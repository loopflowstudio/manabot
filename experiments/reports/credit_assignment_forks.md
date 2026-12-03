# Credit assignment from the TLA/FDN champion

Does changing the actor trace help a trained policy learn when to cast and
when to pass? This exploratory comparison starts each fork from the same
raw `tla_fdn_champion/w384l8@65501` update-400 policy. Each fork uses fresh
Adam, no kickstarting, and the parent's update-400 learning rate and damping
coefficient held constant. Each seat independently draws TLA or FDN with
equal probability.

Wave 1 measures the control-to-control noise floor and the effect of the raw
own-turn trace. Wave 2 compares own-turn λ = 0.00, 0.10 and 0.50 while fixing
selection on decision λ = 0.50. It also tests action-type stratification and
a longer critic trace separately. Wave 3 tests phase-segment λ = 0.70 with
the same fixed selection trace. The four entries in `ADVANTAGE_SCALES` are
provisional. Before launching the scaled arms, measure the update-400 parent
with `filter-replay --population tla-fdn` and commit each trace's
`advantage_scale` from `summary.json` under the matching key.

The [Etude declaration](../credit_assignment_forks.py) selects these arms with
`--wave wave1`, `--wave wave2` or `--wave wave3`. The nine initial runs have a
combined declared cap of $16.20. Compare updates +25, +50 and +100, and +200
if continued. Run held-out evaluation on the owned `mini-r2` pool with
`--stage evaluate --pool mini-r2`. Each set uses 128 paired deals (512 games)
per comparison against `native-v4` and, where available, `fork-control-a` at
the same update. The timing KL curves average by decision across four parent
self-play legs on each of 16 deals per set. The parent generates the same rows
for every fork, and `mini-r2` scores their logits in bf16.

Local QA completed one CPU update of `fork-segment-070` and exercised the
timing callback on one TLA deal. Local `etude smoke` fails to deliver the
declared R2 checkpoint input. The QA update used `etude train --job` with
local CPU settings and the pretrained input. The experimental waves and
`mini-r2` tournaments are pending.
