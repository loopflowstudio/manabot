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
and hashes with the selection rationale in `tla_scene_allocation_fdn.json`
beside the experiment module after the primary readout. All scoring uses CUDA
BF16 and four replay-verified legs per scored deal.
