# Credit assignment from the TLA/FDN champion

Does changing the actor trace help a trained policy learn when to cast and
when to pass? This exploratory comparison starts each fork from the same
`tla_fdn_champion/w384l8@65501` update-400 policy. The design excludes
kickstarting, uses the parent's `actor_critic` filter scope, and holds its
update-400 learning rate and damping coefficient constant. Each seat
independently draws TLA or FDN with equal probability.

Warm-Adam training requires the digest-pinned update-400 learner milestone.
The retained parent outputs contain its raw and EMA policies, and the
update-400 rolling save is absent from the run's R2 location. The current
declaration binds the raw policy from weight-only QA. It starts Adam fresh.
Pin the learner milestone as the training input before running the
warm-Adam comparison. Evaluation continues to use the parent's raw policy.

Wave 1 measures the control-to-control noise floor and the effect of the raw
own-turn trace. Wave 2 compares own-turn λ = 0.00, 0.10 and 0.50 while fixing
selection on decision λ = 0.50. It also tests action-type stratification and
a longer critic trace separately. Wave 3 tests phase-segment λ = 0.70 with
the same fixed selection trace. The 2026-12-03 fork direction specifies
`ADVANTAGE_SCALES` from the reported Phase 0d replay on this parent. Raw output
for that calibration is unavailable. The 16,384-row replay recorded its own
ratios in `scratch/credit-assignment-probe.md`.

The completed 120-root Phase 0c probe found the lowest MSE with phase-segment
λ = 0.70 (0.0911 versus 0.1232 for decision λ = 0.50). Own-turn λ = 0.50 and
game-turn λ = 0.70 tied for the highest cast-versus-pass sign agreement
(41.7% versus 35.8% for decision λ = 0.50).
[Paired probe results](../../scratch/credit-assignment-probe.md#paired-branch-probe)

The [Etude declaration](../credit_assignment_forks.py) selects these arms with
`--wave wave1`, `--wave wave2` or `--wave wave3`. The nine initial runs have a
combined declared cap of $16.20. Default evaluations use +50 and +100, +200
if continued, and the run's final policy. Run held-out evaluation on the
owned `mini-r2` pool with `--stage evaluate --pool mini-r2`. Each set uses 128 paired deals (512 games)
per comparison against `native-v4` and, where available, `fork-control-a` at
the same update. The timing KL curves average by decision across four parent
self-play legs on each of 16 deals per set. The parent generates the same rows
for every fork, and `mini-r2` scores their logits in bf16.

Local QA completed one CPU update of `fork-segment-070` and exercised the
timing callback on one TLA deal. Local `etude smoke` fails to deliver the
declared R2 checkpoint input. The QA update used `etude train --job` with
local CPU settings and the pretrained input. The experimental waves and
`mini-r2` tournaments are pending.
