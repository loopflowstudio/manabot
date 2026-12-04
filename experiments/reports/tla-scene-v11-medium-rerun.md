# Scene and v11 on fresh TLA seeds

Can Scene match v11's learning and active training time on a complete TLA
frontier run? I predict Scene will score at least 55% against v11 at update
400 on each matched seed and reach that update within 1.5× v11's active
training time on single-run L4 hosts. A lower score or higher time ratio on
either seed refutes the prediction. A run that stops early leaves its
update-400 comparison unmeasured and counts against reliable completion.
The treatments generate their own trajectories, so time per update includes
differences in how many decisions their games produce. The paid cap is USD
20, with USD 18 for four training runs and USD 2 for evaluation.

## Training

Use [the frontier recipe](../tla_frontier.py) under
`mtg-609-scene-v11-medium-rerun`. Both families train from scratch on seeds
40903 and 40904, using the same 134 TLA trophy decks, w64 model size,
learning rule, BF16, 16 streams, four native workers, and 16-row collection
and learner chunks. Each run has six hours and a USD 4.50 cap. Save raw
checkpoints every 50 updates through update 400.

V11 uses the repaired hybrid-announcement vocabulary. Scene uses a 1%
unreadable-game allowance in the existing 100-attempt window and retains a
replay receipt for each unreadable decision. Record attempted and completed
games, unreadable counts by cause, discarded samples and action cutoffs
alongside active training time and learner rows.

## Scoring

- Pair Scene and v11 at updates 50, 100, 200 and 400 within each seed on
  all 16 frozen frontier deals. Keep each seed's results visible.
- Score each exported checkpoint independently against the first-64
  `native-v4` heuristic and the retained raw v11 u50 checkpoint from seed
  40902. Pin the learned anchor by URI, SHA-256 and size.
- At update 400, score each run against its own update-50 raw checkpoint.
  Use the first eight frozen deals for these comparisons and both fixed
  anchors, matching the retained [Scene endpoint panel](tla-scene-v11-medium.md#retained-scene-endpoints-on-local-cpu).

Every deal crosses the policies over both decks and both seats. Use the
frontier's scalar Torch float32 evaluation and Command replays. Report
attempted, valid and replayed games, count draws as half a point and
resample whole deals for uncertainty. The deals use the training deck
population. The [original comparison](tla-scene-v11-medium.md) supplied
one matched update-50 point and no v11 update-400 checkpoints.

## Head to head

Scene scored 17 of 64 against v11 at update 400 on seed 40904, below the
predicted 55% threshold. It reached the milestone in 1.20× v11's active
training time on that seed. Scene seed 40903 also delivered update 400 in
9,556.60 active seconds, 2.43× v11's time. Its update-400 score is pending.
Intervals resample the 16 deals as blocks of four games.

| Seed | Update | Scene score | 95% interval | Scene active seconds | v11 active seconds | Time ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40903 | 50 | 7/64 (10.9%) | 3.1–20.3% | 1,426.28 | 635.58 | 2.24× |
| 40903 | 100 | 9/64 (14.1%) | 6.2–21.9% | 2,692.14 | 1,159.49 | 2.32× |
| 40903 | 200 | 3/64 (4.7%) | 0.0–9.4% | 5,237.36 | 2,135.53 | 2.45× |
| 40904 | 50 | 14/64 (21.9%) | 12.5–32.8% | 876.15 | 792.48 | 1.11× |
| 40904 | 100 | 11/64 (17.2%) | 6.2–29.7% | 1,665.09 | 1,548.58 | 1.08× |
| 40904 | 200 | 6/64 (9.4%) | 3.1–17.2% | 3,165.95 | 2,874.21 | 1.10× |
| 40904 | 400 | 17/64 (26.6%) | 17.2–34.4% | 6,242.50 | 5,204.28 | 1.20× |

All 2,400 games scheduled through the first Scene endpoint were attempted,
valid and Command-replayed on local CPU, with no draws or action cutoffs.

## Fixed anchors

Scene seed 40904 won 31/32 against its own update-50 checkpoint (95% whole-deal
interval 90.6–100%). It went from 5/32 to 14/32 against the same retained v11
checkpoint and scored 0/32 against `native-v4` at both endpoints. The completed
v11 arms also improved against their own earlier weights and the retained v11
anchor.

| Run | u50 vs heuristic | u400 vs heuristic | u50 vs retained v11 | u400 vs retained v11 | u400 vs own u50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scene 40904 | 0/32 | 0/32 | 5/32 | 14/32 | 31/32 |
| v11 40903 | 2/32 | 6/32 | 16/32 | 25/32 | 24/32 |
| v11 40904 | 0/32 | 3/32 | 11/32 | 25/32 | 29/32 |

## Launch record

2026-12-03. Etude accepted submission `a8bc211f6c42` at
`256cd61df1c6ab4571a8629df4fe3f392ad61fa8` for four single-run RunPod L4
placements. An earlier submission, `dbf118147263`, expired during source
preparation. Etude released its reservation before the retry.

2026-12-03. The launcher became unreachable over SSH during training. Local
evaluation continued from R2. After v11 seed 40903 delivered its update-400
checkpoint, terminal outcome and diagnostics, RunPod confirmed deletion of
its rental `mtg344-l4-bf29cfe8844e` at 18:18 UTC. RunPod also confirmed
deletion of the v11 seed 40904 rental `mtg344-l4-3f87048138c8` at 18:36 UTC
and the Scene seed 40904 rental `mtg344-l4-9f067cd78baf` at 18:52 UTC after
the same delivery checks.

2026-12-03 19:53 UTC. RunPod confirmed that all four rentals, including
Scene seed 40903's `mtg344-l4-0e2ac84c8169`, were absent. Etude marked all
four runs succeeded with their rentals ended and zero dollars reserved.
The launcher showed USD 3.79 committed, still estimated during RunPod's
billing settlement window.
