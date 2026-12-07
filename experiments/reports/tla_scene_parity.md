# Parity-aligned Scene versus v11 on TLA

**Scene could keep up at the same update count, but it took longer to get
there.** The two Scene seeds scored 46.9% and 60.9% against their matched
v11 controls at update 400 (u400), taking 1.981× and 1.575× as much active
training time. At roughly matched time, one Scene seed lost and the other
played even. That makes this a useful parity baseline, not a case for
replacing v11.

We trained the width-64, two-block packed-GRU Scene policy on the same
134 TLA trophy decks and damped self-play schedule as the
[v11 rerun](tla-scene-v11-medium-rerun.md). Scene used CUDA BF16, 16 streams
and 16-row collection and learner chunks. Reusing the archived v11
checkpoints saved about USD 9 in reserved training budget. The timing is
across single-run L4 rentals in different windows, and the active clock also
includes differences in game trajectories.

## The critic was reading stale card text

The first L4 smoke agreed exactly before the optimizer step. After fused
Adam, the maximum legal log-probability difference stayed small
(0.00004065), but the critic gap reached 0.03125 and all 16 rows missed
the 0.002 tolerance. Fused Adam changed weights without incrementing the
version counters used to key the printing cache. Collection reused stale
vectors, while learning recomputed them.

Scoping pooled printing vectors to a frozen inference session and using the
learner's pooling path on cache misses fixed the tested discrepancy. The
repaired L4 smoke's maximum value gap was 0.001953125 after fused Adam.
The smoke then completed ten updates in 169.77 active seconds. Both full
runs reached u400 with zero unreadable games and zero first-64 drops.

| Scene seed | Scene active s | Matched v11 active s | Scene/v11 | Completed Scene training games | Warm Scene ms per retained row |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50903 | 7,798.87 | 3,937.61 | 1.981× | 6,731 | 7.971 |
| 50904 | 8,196.47 | 5,204.28 | 1.575× | 6,742 | 7.835 |

Collection inference and action selection was the largest timed phase
(2.542–2.567 ms per retained row). Etude estimated USD 2.58 committed
including both smoke attempts. Scoring ran on local CPU.

## What the policies learned

The u400 games sample the training population, not a deck-disjoint holdout.
The v11 u400 duels used 16 crossed deals per seed. Other opponents used
the first eight. Intervals resample the whole four-game deals.

| Scene u400 opponent | Seed 50903 score (95% CI) | Seed 50904 score (95% CI) |
| --- | ---: | ---: |
| Matched v11 u400 | 46.9% [34.4, 59.4] | 60.9% [53.1, 70.3] |
| native-v4 | 21.9% [12.5, 31.3] | 9.4% [3.1, 18.8] |
| Fixed v11 u50 | 87.5% [78.1, 96.9] | 87.5% [75.0, 96.9] |
| Own u50 | 84.4% [68.8, 96.9] | 87.5% [75.0, 96.9] |

Both Scene seeds improved over their early checkpoints. The seed that
played better against v11 did worse against `native-v4`. The different
opponents expose different strengths, and the games do not identify
which decisions caused the split. All 320 games replayed and scored, with
zero draws and no dropped offers across 45,527 policy decisions.

At the v11 u400 time budget, the latest available Scene checkpoint was u150
for seed 50903 and u200 for seed 50904. They scored 29.7% [23.4, 35.9] and
50.0% [39.1, 60.9], respectively. Checkpoints were spaced by 50 updates,
leaving 703.87 s and 971.54 s unused. This is an exploratory fixed-time
comparison, not a measurement at identical elapsed times.

## A cheaper way to score the same decisions

Batching each kind projection, the actor and both critic modules changed
16 calls to one per chunk. On the M4 Max fixture, median whole-chunk
prepare/forward/backward time fell from 48.83 to 37.31 ms for seed 50903
and from 52.74 to 38.33 ms for seed 50904. Scalar outputs were identical,
and the largest batched differences were 9.54e-7 in legal logits and
log-probabilities and 2.98e-7 in value. The top native action never changed.
This fixture did not measure L4 whole-update speed.

Keep the inference-session cache fix. Revisit a recipe change with
same-host timings, tighter checkpoint spacing and deck-disjoint games.
The [L4 throughput follow-up](tla_scene_throughput.md#timing) measures the
later eager Scene scorer against v11 under the same roof.

The [experiment declaration](../tla_scene_parity.py) pins the controls and
crossed-deal schedule.
