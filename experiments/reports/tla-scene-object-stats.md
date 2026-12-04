# Explicit Scene card frames on TLA

Do explicit card frames improve playing strength on TLA decks absent from
training, including some cards absent from training main decks? I predict the
two v2 seeds will average at least 55% against their matched v1 seeds at update
400, and each v2 seed will finish within 1.05× its v1 seed's active L4 training
time. A lower score or a higher time ratio refutes the joint prediction. The
paid cap is USD 15. For each equal-time comparison, take the smaller of the
two active u400 times as the budget and use each arm's latest raw checkpoint
at or below that budget. Report the remaining seconds in each arm.

[The experiment](../tla_scene_object_stats.py) pairs seeds 60903 and 60904
across the current Scene layout and the writer at `50dd3c8fa9`. Both arms
train fresh 64-wide, four-head, two-block GRU Scene policies with the same
frontier learning settings, CUDA BF16, 16 streams, and 16-row execution
chunks. Each training run uses a single RunPod L4 and exports every 50
updates. The CUDA smoke checks train-mode collection and learner parity at
absolute tolerance 0.002 before and after a fused Adam step. Its u10
checkpoint must reopen and replay all four legs of the first held-out deal
before the four medium runs launch.

The frozen panel takes the first 64 qualifying `pools-v2` held-out pairs in
corpus order. It omits indices 5, 6, 8, 15, 26, 27, 30, 35, 38, and 49 within
indices 0–73 because at least one native deck identity appears in the 134-deck
training roster. Every pair retains its original game seed and crosses both
deck assignments and both seats. Score v2 against v1 and both arms against
the matched retained v11 u400 and `native-v4` on all 64 deals. Score each v2
u400 against its own u50 on the first 16. Draws count as half a point. Report
per-seed and pooled scores with 95% intervals from 2,000 whole-deal resamples
using seed 60992001 and the same deal indices across seed pairs. Count
invalid and replay-failed games separately, and withhold the primary score
if either seed lacks a complete replay-verified panel.

## Run record

Frozen source `8281f35744278ac981767695c5384ecf50edbc00`. A local CPU
smoke with two streams and two native workers reached u10 in 58.05 active
seconds. Its raw checkpoint (`091afe037e66526efef7cf093e4fa82def7fd57620573da8f6fe279a879a4abe`)
reopened and all four crossed games on deal 40900 passed Command replay.
This run checks the scoring path before the L4 smoke.

2026-12-04 05:56 UTC. Etude refused launch `ef059ab649df` before acquiring
a machine because its R2 grant token was unavailable to the launcher.
With the grant credential supplied, Etude admitted the same source at
05:58 UTC as `tla_scene_object_stats/scene-v2-smoke@60901`, submission
`2eaca9523cc3`, on rental `mtg344-l4-d5de4ebe2071`.

The CUDA BF16 gate passed. Maximum legal log-probability and value
differences were 0.00004065 and 0.0009765625 before fused Adam, and
0.00002038 and zero after the step. The L4 reached u10 in 130.38 active
seconds, with 160 completed games and 37,144 retained decisions. Its raw
u10 checkpoint has SHA-256
`1fdad0481545a4e38f1bb2bc1a3eb82615ede1e15b1aef6cb1bcb1b676595d4c`.
The stored checkpoint reopened on CPU and passed Command replay on all
four legs of deal 40900 in Etude's
`tla-scene-object-stats-smoke-b9565e709d45`. Etude confirmed deletion of
the smoke rental at 06:03 UTC.

Both retained v11 u400 checkpoints also reopened from their pinned bytes.
Each played all four legs of deal 40900 against the L4 u10 checkpoint,
with all eight games passing Command replay.

| Warm phase, updates 2–10 | Median ms per retained row |
| --- | ---: |
| Native Scene observation encoding | 0.083 |
| Collection preparation | 0.445 |
| Collection forward and action selection | 0.847 |
| Learner forward and loss | 0.945 |
| Learner backward and gradient clipping | 0.923 |
| Active update | 3.614 |

## Matched training

Etude admitted submission `455d2c4c12ce` at 06:08 UTC. Each training
run has its own L4 rental under the same RunPod template.

| Arm | Seed | Source | Rental |
| --- | ---: | --- | --- |
| v1 | 60903 | `50dd3c8fa9` | `mtg344-l4-07137654671a` |
| v1 | 60904 | `50dd3c8fa9` | `mtg344-l4-849cd64755ef` |
| v2 | 60903 | `8281f3574` | `mtg344-l4-a0f8ccb8c8e8` |
| v2 | 60904 | `8281f3574` | `mtg344-l4-167226fb6658` |
