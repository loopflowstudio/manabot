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

## Launch record

2026-12-03. Etude accepted submission `a8bc211f6c42` at
`256cd61df1c6ab4571a8629df4fe3f392ad61fa8` for four single-run RunPod L4
placements. An earlier submission, `dbf118147263`, expired during source
preparation. Etude released its reservation before the retry.
