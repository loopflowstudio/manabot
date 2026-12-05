# Where should the Transformer Scene spend its capacity?

This exploratory screen asks whether a deeper card-program encoder, more board
layers, or a wider board model buys playing strength faster than the standing
v11 `tla-v3` w384l8 recipe. The prediction is that the w256l8-p4 Scene will
lead the equal-active-time screen and finish at least 52% head-to-head against
v11 on held-out TLA. An equal-time result below 50% against v11 or a different
Scene leading the screen would count against that prediction. All seven arms
start from seed 40902 on the same closed-decklist TLA trophy population. One
training seed and potentially unequal GPU co-tenancy limit what the comparison
can establish. The full study, including scoring, is capped at USD 20.

## Design

All Scene arms use the rotary Transformer with card frames off, the
[encoder study's](tla_scene_encoder_2x2.md) selected configuration. Only the two
within-width p2/p6 pairs isolate program depth. The other arms compare whole
allocations.

| Arm | Board width | Board heads | Board depth | Program depth | Board FFN |
| --- | ---: | ---: | ---: | ---: | ---: |
| `scene-w160l8-p2` | 160 | 5 | 8 | 2 | 800 |
| `scene-w160l8-p6` | 160 | 5 | 8 | 6 | 800 |
| `scene-w160l12-p4` | 160 | 5 | 12 | 4 | 800 |
| `scene-w256l8-p4` | 256 | 4 | 8 | 4 | 1,024 |
| `scene-w384l8-p2-m4` | 384 | 6 | 8 | 2 | 1,536 |
| `scene-w384l8-p6-m4` | 384 | 6 | 8 | 6 | 1,536 |
| `v11-w384l8-control` | 384 | 6 | 8 | — | 1,536 |

All arms use the standing LARGE learning schedule (4,000 updates, 10,000
reference steps), 256 rollout streams, and raw checkpoints every 100 updates
through u800. Training is capped at USD 2.28 per arm (USD 15.96 total), leaving
at least USD 4 for scoring. The intended machine is
`colab-g4-s8-1fbbb017ce74`. The training window is set when quoting and queueing,
after reserving 30 minutes for startup and 3.5 hours for the primary scoring
panel. Record actual placement and co-tenancy before comparing timings.

The primary screen uses the latest trained checkpoint at or below the
shortest available active training time. It pairs every arm against native-v4,
each Scene against v11, and every pair of Scenes on 64 certified held-out TLA
deals. The equal-update comparison uses the highest positive update common to
all seven arms. A 32-deal trajectory against native-v4 covers u200, u400, u600
and u800 where available. FDN transfer uses the TLA equal-time checkpoints for
two or three Scene finalists and v11 on 64 frozen FDN deals. Pin those arms
and hashes with the selection rationale after the primary readout. Etude
0.5.3 reserves the sum of compatible evaluation jobs, so declare one stage
per quote. With no selection file the runner declares `equal-time`. Select
the next stage with `{"stage": "equal-update"}`, `{"stage": "trajectory-native"}`,
or `{"stage": "fdn-top", "checkpoints": {...}, "rationale": "..."}` in
`tla_scene_allocation_scoring.json` beside the experiment module. Use the
same file to set `max_hours` and `max_usd` when a later-stage quote needs
different limits. The file selects work without changing TLA match identities.
All scoring uses CUDA
BF16 and four replay-verified legs per scored deal.

## Local gate and launch status

On 2026-12-05, the reduced Etude CPU smoke used the w384l8-p6-m4 policy
with two streams, one transition and 16-row forwards. It exported and reopened
both raw checkpoints and resumed the saved learner and collector from u1 to
u2. Four complete games replayed without mismatch across 607 decisions.
Four empty interrupted prefixes also replayed and are not complete games.

| Checkpoint | Cumulative active training | CPU attempt wall time | Peak RSS | Raw SHA-256 |
| --- | ---: | ---: | ---: | --- |
| u1 | 66.736 s | 78.18 s | 8.23 GiB | `a879a864c657cf0fe960c932513345f8f8e7823bbf8074560a93de1a7a50f683` |
| u2 | 84.280 s | 27.68 s | 3.99 GiB | `5303b0d63dfde938d9e7fbc018a117679e450e6653998b79244a754388268ec9` |

At 20:24–20:27 UTC the named G4 lease still ran through 13:43 UTC on
December 6, but all eight slots were occupied. The dry quote for 13 hours
per arm returned “at its machine limit” and supplied no price. The launcher
confirmed the USD 20 stored limit and USD 0 committed. No cohort was queued.
CUDA parity, warm GPU timings, paid checkpoint digests, and strength results
are unavailable.

At 20:49 UTC a fresh quote placed all seven jobs on the same already rented
G4, `colab-g4-s8-5424c0e0f69b`, alongside one evaluation. Its lease ran through
12:52 UTC on December 6. The window was reduced to 11.9 hours per arm to
reserve 30 minutes for startup and 3.5 hours for scoring. Etude quoted
USD 11.92 for the first wave (about USD 1.70 per arm) against the USD 15.96
training reservation and USD 20 study ceiling. The quote did not rent another
machine.

The first submission (`64a6d8e89987`) expired during Git source preparation
without starting a job or incurring spend. On retry, Etude verified a shared
source receipt for the identical seven revisions before opening the
reservation. The refreshed quote was USD 11.83 at 11.8 hours per arm.
Etude admitted all seven `@40902` runs at `d753675b26cf` and recorded USD 15.96
committed under the USD 20 ceiling. This was a reservation, not settled spend.

Actual placement differed from the quote. The w160l8 p2/p6 pair landed on
`colab-g4-s8-1fbbb017ce74`. The w160l12, w256l8, w384l8 p2/p6, and v11
arms landed on `colab-g4-s8-5424c0e0f69b`. The two isolated program-depth pairs
remain same-host. Compare warm timing only with the observed occupancy in
view, and report the cross-host equal-time contrasts as exploratory. At
21:02 UTC Etude listed the two w160l8 arms in setup and the other five as
running. The retained output did not yet show a completed CUDA gate, a
positive-update checkpoint, or a score.
