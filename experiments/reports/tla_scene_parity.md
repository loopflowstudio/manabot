# Parity-aligned Scene on TLA

Can the parity-aligned Scene policy match the retained v11 controls at
update 400? I predict both fresh Scene seeds will score at least 45% in
their paired head-to-head evaluation and reach update 400 within 1.5× their
matched v11 control's active training time. A lower score, a higher time
ratio, or a run stopping before update 400 refutes the prediction. The paid
cap is USD 12, including up to USD 10 for the two training runs and USD 2
for the smoke and evaluation.

## Training

[The recipe](../tla_scene_parity.py) uses the same 134 TLA trophy decks and
damped self-play schedule as [the R11 rerun](tla-scene-v11-medium-rerun.md).
Scene uses width 64, four heads, two blocks, a packed GRU, and a maximum
learning rate of 1e-4. Training uses CUDA BF16, 16 streams, four native
workers, 16-row collection and learner chunks, first-64 action overflow,
and the 1% unreadable-game allowance. Each medium run exports raw
checkpoints every 50 updates. The ten-update smoke also checks every legal
log-probability and value from collection and learner forwards in train
mode before and after one Adam step, at absolute tolerance 0.002 in BF16.

Reuse v11 seed 40903 for Scene seed 50903 and v11 seed 40904 for Scene seed
50904. Both controls completed on single-run L4s. The recipe pins checkpoint
bytes and their recorded active training seconds. The pinned v11 policy
reproduces its replay after the shared exhaust calculation was refactored.
Control reuse saves about USD 9 in reserved training budget. Timing compares
recorded runs across hosts and time windows, and whole-update timing includes
the different trajectories the policies produce.

## Scoring

Score each Scene u400 against its retained v11 u400 on 16 frozen deals and
against `native-v4`, the fixed v11 u50 from seed 40902, and its own u50 on
the first eight deals. Cross every deal over both decks and both seats
using the frontier's scalar Torch float32 evaluator and Command replay.
Count a draw as half a point and resample whole deals for 95% intervals.
Report attempted, valid and replayed games, checkpoint digests, and active
time and per-row profiler readings. Record game-error and first-64 cutoff
counts alongside the results. The deals sample the training population.

## Launch record

2026-12-03 20:04 UTC. Etude admitted the ten-update L4 smoke as
`tla_scene_parity/scene-smoke@50901` in submission `4d59771be6cb`, at frozen
revision `83be8c72f0b0a0ec1a80c6f2c383bf9c8598bc56`. The launcher holds the
USD 12 experiment ceiling.

2026-12-03 20:08 UTC. The L4 failed the train-mode CUDA BF16 parity gate
after one Adam step. The largest legal log-probability difference was
0.00004065. The value difference reached 0.03125 against a tolerance of
0.002, with all 16 rows outside tolerance. Both differences were zero
before the step. Setup stopped before training began, so update-10
timings, a checkpoint digest, and comparison scores are unavailable.
RunPod confirmed rental `mtg344-l4-1944ad98d06e` was absent. Etude reported
USD 0.03 in estimated committed spend for the experiment.

Scene's collection cache keys its encoded printings on PyTorch parameter
version counters. Forcing fused Adam on CPU reproduced the mismatch.
Fused Adam changed their weights without incrementing those counters.
Invalidating the cache after the step restored CPU parity to a maximum
value difference of 2.98e-7. The update-400 prediction remains untested.
