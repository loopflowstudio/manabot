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

Scene's card frames put rules-derived stats on each visible occurrence. For
each seat with a disclosed decklist, remaining sideboard inventory is projected
when that seat's disclosed main deck or a visible in-game object can access
outside the game. Active offers, selections, and public reveals carry their own
nodes. The held-out scores below come from the frozen writing revisions.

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

All four runs completed 400 updates. Every logged training game completed,
with zero unreadable games. Both v2 seeds exceeded the 1.05× active-time
ceiling, refuting the timing part of the prediction.

| Seed | v1 active s | v2 active s | v2/v1 | v1 games / rows | v2 games / rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| 60903 | 3,302.03 | 3,483.77 | 1.0550× | 6,714 / 1,020,775 | 6,714 / 1,059,955 |
| 60904 | 3,366.90 | 3,543.97 | 1.0526× | 6,745 / 1,037,063 | 6,693 / 1,053,356 |

The warm phase medians cover updates 2–400. All times below are milliseconds
per retained row. The active update combines collection and learning. The
update-400 comparison also reflects the different numbers of retained rows.

| Phase | v1 60903 | v2 60903 | v1 60904 | v2 60904 |
| --- | ---: | ---: | ---: | ---: |
| Native Scene observation encoding | 0.068 | 0.079 | 0.072 | 0.079 |
| Collection preparation | 0.397 | 0.439 | 0.407 | 0.458 |
| Collection forward and action selection | 0.897 | 0.912 | 0.900 | 0.929 |
| Learner forward and loss | 0.769 | 0.777 | 0.758 | 0.793 |
| Learner backward and gradient clipping | 0.751 | 0.755 | 0.722 | 0.773 |
| Active update | 3.179 | 3.254 | 3.182 | 3.346 |

Etude confirmed deletion of all four training rentals by 07:11 UTC.

## Equal-time checkpoint selection

For both seed pairs, the v1 u400 checkpoint sets the budget and v2 u350
is the last stored checkpoint within it.

| Seed | Budget and v1 active s | v1 unused s | v2 active s | v2 unused s |
| --- | ---: | ---: | ---: | ---: |
| 60903 | 3,302.03 | 0.00 | 3,114.50 | 187.54 |
| 60904 | 3,366.90 | 0.00 | 3,166.88 | 200.01 |

## Scored checkpoint bytes

| Arm | Seed | Update | SHA-256 |
| --- | ---: | ---: | --- |
| v1 | 60903 | 400 | `536826d0d00e852ca787e3a7454692909919a9dfdac9dd107bc40e33230f2b64` |
| v1 | 60904 | 400 | `bc810072bd8c075f5f4e01554b8926d8f86ef45e624c4716dbd2539c3a872685` |
| v2 | 60903 | 50 | `b1a0d77b7afb0e6c00002b6e1b1412bb2897ad0283f67913d177ec452065650a` |
| v2 | 60903 | 350 | `39687ed4ee9ff8798d16aa0c05f7a5d97d037ef7214841e64c2e7564f71edc67` |
| v2 | 60903 | 400 | `7059808a1865f3eeec80b0cb36cce432eb5b89cb6e1702e92e7010ccf13bdb7a` |
| v2 | 60904 | 50 | `860594f3a1f6adc9f44de9153f58fbdfecebda810f6c1bb4ce5e6f84603237d3` |
| v2 | 60904 | 350 | `5d1ee5786f044a7ca1596b39b0d0134a1f79d2a5d531582ec86ead360f6ae0b7` |
| v2 | 60904 | 400 | `ca65f37165db548519982a2f60f01bfe0842da2b68e97e17fc6f7cd3ba28e377` |
| v11 | 40903 | 400 | `1ada9817e6456ae70c0b7011616da6561d7fd7f4de03b01de259d0f63968a632` |
| v11 | 40904 | 400 | `939434ad4f8feece115d056b517e3a90154a48651b138f7378b94c62a5c7a82d` |

## Held-out scores

The joint prediction was refuted. At update 400, v2 scored 51.0% against v1
across the two seed pairs (95% whole-deal interval 47.7–54.1%), below the
predicted 55%, and both active-time ratios exceeded 1.05×. The two u400
seed panels plot 137 and 124 wins out of 256 games each. At equal active
time, v2 u350 scored 43.4% against v1 u400. Both
v2 seeds improved over their own u50 checkpoints and both families
scored around 54% against retained v11 u400. The native heuristic
remained ahead of both Scene families.

Each cell gives the first policy's score and its 95% interval. Each
seed contributes 256 games per comparison and 64 against its own u50.

| First policy vs opponent | Seed 60903 | Seed 60904 | Pooled |
| --- | ---: | ---: | ---: |
| v2 u400 vs v1 u400 | 53.5% (48.4–58.6) | 48.4% (43.8–53.1) | 51.0% (47.7–54.1) |
| v2 u350 vs v1 u400, equal time | 43.0% (38.3–48.0) | 43.8% (39.1–48.4) | 43.4% (40.0–47.3) |
| v2 u400 vs v11 u400 | 52.3% (48.0–56.6) | 55.9% (50.8–60.9) | 54.1% (50.8–57.4) |
| v1 u400 vs v11 u400 | 55.1% (50.0–60.5) | 53.9% (48.8–59.4) | 54.5% (50.8–58.4) |
| v2 u400 vs native-v4 | 17.2% (12.9–21.9) | 18.4% (14.1–23.0) | 17.8% (14.3–21.5) |
| v1 u400 vs native-v4 | 16.8% (12.5–21.1) | 16.4% (11.7–21.5) | 16.6% (12.7–20.9) |
| v2 u400 vs own u50 | 79.7% (65.6–92.2) | 82.8% (71.9–92.2) | 81.2% (73.4–89.1) |

Etude evaluation `tla-scene-object-stats-comparison-ff4b3b0d3275`
played 800 deals in 431 seconds on four local Torch CPU workers in
float32. All 3,200 games were valid and passed Command replay. There were
zero failed replays, invalid games, and draws.

At 07:18 UTC Etude listed an estimated USD 0.41 committed against the
USD 15 ceiling. RunPod's final bill was pending. All five rentals had
confirmed deletions, and local evaluation used no rental.
