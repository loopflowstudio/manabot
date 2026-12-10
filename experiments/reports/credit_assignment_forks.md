# Credit assignment when both casting and passing are legal

In an offline probe of the TLA/FDN champion, forcing a cast on the
opponent's turn scored **4.53 points worse** than forcing a pass
(paired SE 1.48 points). The Main 1 and Main 2 estimates were each
within one standard error of zero. A separate replay showed that
changing the trace clock also changes which decisions the actor sees.
The forks are designed to separate those two effects. They have yet to
produce held-out scores.

## Offline probe evidence

Both probes use the same raw update-400 policy. The filter replay
collected 16,384 rows on the owned Mini in 234.36 seconds, peaking at
11.52 GB. It covered 3,488 observed own-turn rounds. Batch cuts account
for 94.44% of trajectory endings, so this is a readout of the sampled
training rows rather than complete games.

The table gives retained shares of the 6,142 passes and 2,315 casts.
Under fixed selection, the actor rows are chosen by the decision-0.50
trace while the training advantage can come from a different trace.

| Trace | Advantage SD | Global pass / cast retention | Fixed selection pass / cast |
| --- | ---: | ---: | ---: |
| Decision 0.50 | 0.0986 | 11.9% / 38.4% | 11.9% / 38.4% |
| Decision 0.85 | 0.1514 | 12.3% / 35.1% | 11.9% / 38.4% |
| Own-turn 0.00 | 0.1713 | 22.1% / 30.7% | 11.9% / 38.4% |
| Own-turn 0.50 | 0.1991 | 21.4% / 31.4% | 11.9% / 38.4% |
| Phase-segment 0.70 | 0.1590 | 20.1% / 29.8% | 11.9% / 38.4% |
| Non-pass 0.50 | 0.1188 | 27.4% / 27.0% | 11.9% / 38.4% |

More retained passes overall did not mean more examples of waiting on
the opponent's turn. Among passes with a cast available, global
own-turn 0.50 kept 25.4% in Main 1 and 10.9% on the opponent's turn.
Phase-segment 0.70 kept 16.6% and 21.8% respectively. Stratifying by
action type brought aggregate pass and cast retention to about 25%
each, but pass retention still differed by phase.

### Advantage scales

Changing the trace also changes the magnitude of the learning signal.
On rows selected by decision-0.50, the scales below are the ratio of
mean absolute decision-0.50 advantage to the alternative's mean
absolute advantage. The recipe's declared constants are smaller
than the replay estimates. The raw output behind the declared values
was unavailable, so this replay does not establish which scales
generalize to later batches.

| Trace | Declared scale | Replay scale | Declared vs. replay |
| --- | ---: | ---: | ---: |
| Own-turn 0.00 | 0.7478 | 0.8065 | −7.3% |
| Own-turn 0.10 | 0.7291 | 0.7922 | −8.0% |
| Own-turn 0.30 | 0.6808 | 0.7552 | −9.9% |
| Own-turn 0.50 | 0.6122 | 0.7033 | −13.0% |
| Phase-segment 0.70 | 0.7166 | 0.7836 | −8.6% |

### What happened after a forced cast or pass

All 1,920 paired continuations completed across 120 held-out roots,
split evenly across timing buckets. The deltas are cast minus pass,
with paired standard errors, not confidence intervals.

| Timing | Pairs | Win delta (points) | Paired SE (points) |
| --- | ---: | ---: | ---: |
| Main 1 | 640 | +0.78 | 2.83 |
| Main 2 | 640 | −1.56 | 1.66 |
| Opponent turn | 640 | −4.53 | 1.48 |
| Overall | 1,920 | −1.77 | 1.21 |

Phase-segment 0.70 had the lowest pooled mean squared error (0.0911
vs 0.1232 for decision 0.50), but only 35.0% sign agreement vs 35.8%.
Own-turn 0.50 and game-turn 0.70 had the best sign agreement (41.7%)
and about 57% lower squared bias than decision 0.50. These traces
trade off different errors. The probe does not tell us which one
will improve the learned policy.

## Which forks to run

Start with two unchanged controls to measure the noise floor and a raw
own-turn fork to see what changing both credit and selection buys.
Use the fixed-selection own-turn and phase-segment arms to separate
credit from row selection. Action-type stratification and a longer
critic trace are separate comparisons.

All start from the same trained policy, keep the parent's update-400
learning rate and damping, and remove kickstarting. The current
declaration loads raw weights and starts Adam fresh. A warm-Adam
claim needs the pinned learner milestone, which was absent from the
retained parent outputs. Local QA covered one CPU update and the timing
callback on one deal. The nine initial runs have a declared cap of
$16.20, not recorded spend.

Keep the current trace pending fork results. Revisit if a candidate
beats the control-to-control spread in held-out play and the timing
readout changes in a useful way. Compare at equal updates on 128
crossed deals per set and use the parent's fixed evaluation rows for
timing KL, so the fork cannot change which situations are measured.

## Evidence

[Experiment declaration](../credit_assignment_forks.py) ·
[Offline probe CLI](../../docs/learning.md#comparing-clocks-offline).
The raw policy was the TLA/FDN champion at update 400. The separate
500-root probe did not yield a recovered summary.
