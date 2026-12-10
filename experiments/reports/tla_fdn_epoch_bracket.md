# Two epochs learned faster per rollout, not per hour

On a packed L40S, two passes through each rollout put the 50/50 TLA and
Foundations policy ahead at updates 200 and 300. Once the time for the extra
passes was counted, the lead disappeared. At update 400, the two-epoch arm
scored **50.4% ± 3.1 points** against the one-epoch control after **7.97 vs
5.70 active hours**. Keep one epoch at the baseline learning rate here.

## Why try more passes?

The fresh `w384l8` recipe uses 256-row minibatches, which brought Adam steps
per rollout down from about 215 in smaller-minibatch runs to about 40.
More epochs could recover some of those steps. A higher learning rate
could instead make each step larger without adding learner passes.

Six from-scratch arms shared a seed and a six-slot L40S. Each seat drew TLA
or FDN with equal probability. The baseline used one epoch at a rate of
0.0001. The higher-rate arms scaled both the cap and the decay numerator
to hold their intended rates through update 400.

## The mid-run gain vanished on the clock

These are pooled head-to-head scores against the one-epoch control.
Half-widths are 95% deal-clustered intervals, not training-seed intervals.
Each deal crosses decks and seats, with 32 deals per set at updates
100–300 and 64 per set at update 400. Evaluation used raw policies and
no search.

| Arm | Update 100 | Update 200 | Update 300 | Update 400 | Active hours to u400 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 epoch, baseline rate | 50.0% (ref) | 50.0% (ref) | 50.0% (ref) | 50.0% (ref) | 5.70 |
| 2 epochs, baseline rate | 53.1% ± 4.4 | 56.6% ± 4.9 | 54.7% ± 4.6 | 50.4% ± 3.1 | 7.97 |
| 2 epochs, 3× rate | 54.3% ± 4.7 | 54.3% ± 4.7 | 55.1% ± 5.1 | 48.2% ± 3.6 | 7.88 |
| 4 epochs, baseline rate | 43.4% ± 5.0 | 48.8–49.2%* | 44.9% ± 4.5 | 43.2% ± 3.2 | 10.42 |
| 4 epochs, 3× rate | 44.9% ± 4.9 | 40.6% ± 5.0 | 44.9% ± 4.6 | 37.7% ± 3.2 | 10.34 |
| 1 epoch, 4× rate | 44.9% ± 4.5 | — | — | — | Stopped at u107 (1.79 h) |

\*One timed-out TLA game stays in the denominator, with pooled outer 95%
interval [44.5%, 53.7%]. In total 13,821 of 13,824 scheduled games scored.
The other two unscored games exceeded observation capacity. The 4× rate
arm stopped on a CUDA memory spike, leaving no later strength readout.

At the baseline rate, two epochs gained more on FDN than on TLA in the
middle of training. The heuristic comparison told the same story.
By update 300 the two-epoch arm was at 44.5–44.9% against native-v4,
roughly what the control reached at update 400 (44.3%), but had taken
6.32 hours to get there instead of 5.70. At equal update 400 the paired
heuristic advantage narrowed to 2.9 ± 4.0 points.

| Baseline-rate two-epoch checkpoint | One-epoch comparison | Pooled head-to-head [95% CI] |
| --- | --- | ---: |
| u200 at 4.37 h | u300 at 4.21 h | 49.6% [44.7%, 54.5%] |
| u300 at 6.32 h | u400 at 5.70 h | 50.4% [45.2%, 55.5%] |

The higher-rate two-epoch arm fell to 45.7% ± 4.4 points at the later
matched-time comparison. Four epochs scored 32.0–43.8% in their
matched-time comparisons. When all six slots were active, two epochs
cost 83.0–83.6 seconds per update and four cost 136.8–137.3, against
59.2 for the control. Contention changed as arms finished, so those
six-slot timings are more comparable than whole-run averages. The
launcher estimated $10.84 in training cost, and evaluation on the owned
Mini added no rental cost.

## What the optimizer did differently

One, two and four passes took about 40, 82 and 160 Adam steps per update.
The KL divergence from the rollout policy rose from 0.014 to about 0.028
and then 0.055–0.057. Clipping rose from 8.1% to 15.5–17.4% and then
37.0–37.2%. Four epochs produced higher policy entropy (0.528–0.564
vs 0.341) despite lower logit-partition RMS.

That is evidence of more policy drift on reused data, not a numerical
breakdown. Critic explained variance stayed between 0.917 and 0.929,
and there were no rejected or skipped steps, nonfinite values, or
legal-probability underflows across 2,106 delivered updates. The sweep
does not isolate which change accounts for the weaker play.

## What to keep and when to revisit

Keep one epoch at `learning_rate_max=0.0001` and
`learning_rate_scale=0.5`. Drop four epochs and 3×–4× rates from sweeps
in this regime. Two baseline-rate epochs are still worth revisiting if
compiled CUDA or less-contended hardware makes extra passes cheaper, or
if a longer-run comparison reopens the equal-update gap. Look for
matched-time strength across independent seeds. A modest 1.5×–2× rate
change at one epoch remains a separate question.

## Evidence

[Experiment declaration](../tla_fdn_epoch_bracket.py) · [Artifact manifest](../data.manifest.json)
(checkpoints, game outcomes, and `epochs_lr_bracket.svg` under
`experiments/data/mtg696/`).
