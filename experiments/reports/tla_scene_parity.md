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

2026-12-03 20:36 UTC. Etude retried the same smoke run at
`0ebc997d0337deb899cc7c9e54d5fecdc918f955` (attempt `2fad58847332`).
The retry uses the remainder of the original 0.5-hour and USD 1 smoke
allowances. The smoke declaration permits two attempts. The original
failed setup is retained as attempt `cbb3313c8ff6`. Scene now keeps pooled
printing vectors inside each frozen inference session and uses the learner's
printed-program pooling for cache misses.

With fused Adam forced on CPU at the repaired revision, the maximum legal
log-probability error was zero before and after the step. The maximum value
error was 1.19e-7 before and 2.38e-7 after. Both retained v11 u400 checkpoints
reopened from their pinned bytes on the synced engine. Each played all four
legs of deal 21591000 against `native-v4`, and all eight games passed
Command replay. The archived game receipts remain tied to their original
engine and catalog.

The repaired L4 setup passed both parity tests. CUDA BF16 maximum legal
log-probability and value errors were 7.63e-6 and zero before the fused Adam
step, and 3.79e-5 and 0.001953125 after it. The value tolerance was 0.002.

The smoke finished ten updates in 169.77 active training seconds. It
retained 36,174 decisions across 160 completed games, with no unreadable
games or first-64 drops. The raw u10 checkpoint has SHA-256
`4c86b4af635ec745e1d7d7d606d53757047e1647e827671d70da5597f8507b5f`.

| Warm phase, updates 2–10 | Median ms per retained row |
| --- | ---: |
| Native Scene observation encoding | 0.079 |
| Collection preparation | 0.518 |
| Collection forward and action selection | 1.493 |
| Learner forward and loss | 1.120 |
| Learner backward and gradient clipping | 1.130 |
| Active update | 4.673 |

The u10 checkpoint reopened through the scalar frontier evaluator and played
all four legs of deal 21591000 against `native-v4`. All four passed Command
replay. RunPod confirmed both smoke rentals absent. Etude listed about USD
0.09 committed after the smoke retry.

## Update-400 training

Both seeds finished at the repaired revision on separate L4 rentals. Each
exceeded its 1.5× active training time threshold, refuting the joint
prediction on time.

| Scene seed | Scene active s | Matched v11 active s | Time ratio | Completed training games | Retained decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50903 | 7,798.87 | 3,937.61 | 1.981× | 6,731 | 976,989 |
| 50904 | 8,196.47 | 5,204.28 | 1.575× | 6,742 | 1,045,657 |

Both training ledgers recorded zero game errors and zero first-64 drops.
Timing rows cover updates 2–400 and use the retained row count as denominator.

| Warm phase | 50903 median ms per row | 50904 median ms per row |
| --- | ---: | ---: |
| Native Scene observation encoding | 0.125 | 0.124 |
| Collection preparation | 0.878 | 0.888 |
| Collection forward and action selection | 2.542 | 2.567 |
| Learner forward and loss | 1.731 | 1.692 |
| Learner backward and gradient clipping | 2.126 | 1.980 |
| Active update | 7.971 | 7.835 |

| Scene seed | Update | Raw checkpoint SHA-256 |
| --- | ---: | --- |
| 50903 | 50 | `d6a6872b6965c2aebe32fb447b1a3bc839625101e3700202dfc7ccdf586d96fd` |
| 50903 | 400 | `9d7a9dfd8959e79f5f176b8be90239798cef0b627522ec0b016a90e1e419aace` |
| 50904 | 50 | `d755cecf62c02a19d4cc5935340af6aa4a303349caadccc4c14097b6529b5f86` |
| 50904 | 400 | `906ee8825623279647e8c0475ee4b66e94b8c15c1198cf2a09f0b85719f36ba3` |

2026-12-03 23:16 UTC. RunPod confirmed both u400 rentals absent
(`0301699b36bf` and `afba19da0351`). Etude reported USD 2.58 estimated
committed against the USD 12 experiment cap, including both smoke attempts.
Scoring uses local CPU workers.

## Paired scores

Both Scene seeds cleared the predicted 45% score against their matched v11
u400 checkpoint. Both improved over their own u50 checkpoint and beat the
fixed v11 u50 anchor. The native heuristic remained ahead of both seeds.

| Scene seed | Opponent | Wins / games | Score | Whole-deal 95% interval |
| --- | --- | ---: | ---: | ---: |
| 50903 | v11 u400 seed 40903 | 30 / 64 | 46.9% | 34.4–59.4% |
| 50903 | native-v4 | 7 / 32 | 21.9% | 12.5–31.3% |
| 50903 | v11 u50 seed 40902 | 28 / 32 | 87.5% | 78.1–96.9% |
| 50903 | Own u50 | 27 / 32 | 84.4% | 68.8–96.9% |
| 50904 | v11 u400 seed 40904 | 39 / 64 | 60.9% | 53.1–70.3% |
| 50904 | native-v4 | 3 / 32 | 9.4% | 3.1–18.8% |
| 50904 | v11 u50 seed 40902 | 28 / 32 | 87.5% | 75.0–96.9% |
| 50904 | Own u50 | 28 / 32 | 87.5% | 75.0–96.9% |

Etude evaluation run `tla_scene_parity-agents-v1-1e9bf68ce288` attempted all
320 crossed games. All 320 were valid and passed Command replay. The 45,527
policy decisions had zero first-64 drops. There were zero draws. Each
interval resamples the complete four-game deal with replacement, using
2,000 draws and the frozen protocol's bootstrap seed.

The matched v11 u400 digests are
`1ada9817e6456ae70c0b7011616da6561d7fd7f4de03b01de259d0f63968a632`
and `939434ad4f8feece115d056b517e3a90154a48651b138f7378b94c62a5c7a82d`.
The fixed v11 u50 digest is
`4e3ab109c8795a39739ae3b771da7d3ff748cbd60e345a663ddf12ad965fce9b`.

## Exploratory fixed-time readout

Each pair uses the latest stored Scene checkpoint within the matched v11
u400 active training budget. Checkpoints were exported every 50 updates.
The next stored Scene checkpoints arrived at 4,260.95 s and 5,226.42 s,
respectively. The unused time reflects that checkpoint spacing.

| Scene seed and update | v11 u400 seed | v11 budget (s) | Scene active time (s) | Unused (s) | Wins / games | Score | Whole-deal 95% interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50903 u150 | 40903 | 3,937.61 | 3,233.74 | 703.87 | 19 / 64 | 29.7% | 23.4–35.9% |
| 50904 u200 | 40904 | 5,204.28 | 4,232.74 | 971.54 | 32 / 64 | 50.0% | 39.1–60.9% |

Etude run `8577cd97d022` scored the same 16 frozen deals for each pair,
crossing both seats and deck assignments. All 128 attempted games were
valid and passed Command replay. There were no draws or first-64 drops
across 19,304 policy decisions. The intervals use 2,000 whole-deal
resamples and the frozen bootstrap seed.

These are checkpoints from the original training runs, evaluated locally in
Torch float32 with the synced engine and batched scoring. The readout used
no rental.

| Scene checkpoint | Raw SHA-256 |
| --- | --- |
| 50903 u150 | `a0a2117f6ec6bc0a5c81670dbde513db2150af5fba931cb0511460f3614e5ffe` |
| 50904 u200 | `d7b9b7f60536801a352c7284d0a5fbe688e20133a557cd2e055700a6e55e13b8` |

## Batched Scene scoring on CPU

The same 16 retained decisions from the Opt fixture were prepared and scored
before and after batching, using each reopened Scene u400 checkpoint. The chunk
repeats two decisions from separate native batches, with 16 and 17 nodes
and three and two offers. Each of the four kind projections, the actor,
and both critic modules went from 16 calls to one per chunk.

Times are median CPU milliseconds per chunk on one Torch thread on an
Apple M4 Max. For each checkpoint, 100 paired samples alternated which
implementation ran first after 15 warmup pairs. Preparation includes the
host-to-Torch conversion. The total is the median of whole chunks.

| Scene seed | Scoring | Preparation | Forward | Backward | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 50903 | Per game | 5.56 | 18.62 | 24.85 | 48.83 |
| 50903 | Batched | 5.34 | 13.54 | 18.24 | 37.31 |
| 50904 | Per game | 5.61 | 18.38 | 26.62 | 52.74 |
| 50904 | Batched | 5.35 | 13.37 | 18.03 | 38.33 |

The chunk used 24% and 27% less CPU time. Scalar logits and values were
identical. In the 16-row chunk, the maximum absolute differences were
`9.54e-7` in legal logits and log-probabilities and `2.98e-7` in value.
The highest-scoring native slots were identical. The timings cover this
CPU fixture. Full-update L4 timing with batched heads remains unmeasured.
