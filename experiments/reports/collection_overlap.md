# Keeping self-play streams busy without a second pipeline

**Exact quota collected faster on L4, but the collector shipped serial.**
Filling every stream raised error-free collection throughput by 38% at
`w160l8` and 17% at `w384l8`. Rust input preparation and batched readback
removed enough work that a second cohort was no longer worth its
complexity. Exact quota stays opt-in because it changes where the critic
bootstraps.

## Ending the update at a row count

The first comparison used fresh TLA trophy policies on solo RunPod L4s
with 256 streams, four native workers, and two Torch threads. Exact
quota targeted 47,616 learner rows per update. The complete-game arms
produced about 57k rows with the fresh policies, so whole-update time
includes different learner work. Collection rate counts decisions per
second after warmup.

| Model | Complete games | Exact quota | Idle stream-steps/update, complete → exact | Active update, complete → exact |
| --- | ---: | ---: | ---: | ---: |
| `w160l8` | 1,885 dec/s | 2,597 dec/s | 118,768 → 0 | 58.3 → 40.4 s |
| `w384l8` | 1,078 dec/s | 1,260 dec/s | 152,470 → 0 | 108.9 → 82.4 s |

Exact quota made 186 full-width policy calls instead of roughly 640–740
increasingly empty calls. Including updates with recovered game failures,
the gains fell to 1.23× and 1.06× in the first implementation: a failed
stream had to refill its own quota alone. Moving to a pool-wide target
limits that tail to less than a round. The failed updates were not
retimed on the new path.

At a cut, the waiting seat's bootstrap differed from its next
own-decision value by a mean absolute 0.13–0.39 for `w160l8` and
0.11–0.22 for `w384l8`. Opponent moves and the intervening weight update
also contribute to that difference. This is not evidence of critic bias,
and the overlap learning test below compared two exact-quota collectors,
not exact quota with complete games.

## Why the second cohort went away

Two cohorts were meant to hide one batch's host preparation and stepping
behind the other's policy forward. On the first L4 comparison, narrow
throughput stayed flat (2,425 → 2,434 decisions/s) while wide throughput
rose from 1,312 to 1,640 (+25%). On the narrow model, splitting the batches
increased both inference and preparation time instead of hiding them.

A later prototype with deferred CUDA readback and persistent workers
improved narrow throughput by 27.7%. The comparable wide repeat improved
20.4%, but that reading came from one eligible update on two hosts.
Two earlier wide-model pipelined updates spent 105.02 and 279.97 seconds
in native stepping, versus 2.68–3.89 seconds on the first three. The stalls
did not recur in the repeats and their cause remains unknown.

| `w160l8` learning arm | Seed | u10 score / 128 | u20 | u30 | Mean score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial | 40903 | 20 | 43 | 61 | 32.29% |
| Serial | 40904 | 20 | 46 | 60 | 32.81% |
| Pipelined | 40903 | 18 | 48 | 60 | 32.81% |
| Pipelined | 40904 | 20 | 46 | 55 | 31.51% |

All 384 matches against the held-out heuristic finished without invalid
games. The mean gap was −0.39 percentage points for pipelining, within the
0.52-point spread of the serial seeds. At u30 alone pipelining trailed by
2.34 points. These are short-run observations, not a strength equivalence
claim. The serial path ultimately left only about 4.5–5.3 seconds of host
work per L4 update, with overlap projected to add about 3% to whole-update
throughput as models grow.

## What made it into the collector

- **Prepare in Rust.** L4 preparation fell from 3.79 to 1.92 seconds per
  narrow update and from 4.53 to 2.19 seconds wide. Collection moved +12.2%
  and −6.8%, respectively, across separate rentals. On the M4 Max, reserving
  alignment padding up front cut one-worker preparation from a median 10.60
  to 7.65 ms on 256 mid-game rows. Prepared data matched byte for byte
  across 40 layouts.
- **Keep scoped stepping.** Persistent workers changed serial L4 collection
  by −7.9% and +0.8%. The larger MLX throughput changes coincided with policy
  timing and host-load changes, while native stepping itself saved just 20
  and 104 ms per update.
- **Defer collection readback.** CUDA queues results behind one event.
  MLX uses one synchronization instead of five for one-chunk scalar
  collection and instead of six for WDL. Metal checks preserved exact
  draws and the sampling key on rejection. Pooled MLX collection improved
  3.9% and 3.0% on the two widths, with host-load variation.
- **Read learner checks once per logical minibatch.** CPU comparisons
  were exact, and Metal rejection preserved weights and Adam state for a
  clean retry. Pooled L4 learner throughput changed by +0.75% and whole
  updates by −0.45%. Narrow MLX learner changes ranged from +25.8% to
  −67.5% with host-load drift, so the timings do not establish a speedup.

## What to revisit

Keep complete games as the default until a matched learning trial checks
exact quota's bootstrap and playing strength. Revisit overlap only if
host work again costs a substantial share of a full update after native
preparation and deferred readback. Use paired runs on the same host to
separate contention from rental-to-rental noise.

## Evidence

The [driver](../collection_overlap.py) holds the closure comparison.
The closure and first overlap panels cost about $0.80 total. Follow-up
throughput and learning receipts are in the MTG-526 Etude runs.
