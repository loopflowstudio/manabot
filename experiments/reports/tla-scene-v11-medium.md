# Scene and v11 over 400 TLA updates

Does Scene learn reliably enough to make up for its higher cost per update on
the TLA frontier? I predict that Scene will score at least 55% against v11 at
update 400 on each of two matched seeds and reach that milestone within 1.5×
v11's active training time on matched L4 hosts. Either seed falling below 55%
or exceeding the time ratio refutes the prediction. A stopped run leaves that
seed's endpoint unmeasured and counts against reliable completion. The paid
cap is USD 14, covering four USD 3 training runs and USD 2 for evaluation.

## Method

Use the `MEDIUM` cohort's 400 updates, 50-update checkpoint cadence and
seeds 40901 and 40902. Both arms use the frontier w64 model size (width 64,
two trunk blocks, four heads), 16 streams, four native workers, 16-row
collection and learner chunks, BF16, the same learning rule and the same
134-deck TLA trophy population. Decision memory, event history and belief are
disabled. Each training attempt has a six-hour limit, sized using the
[ten-update L4 run](tla-scene-v11-small.md).

Compare the raw checkpoints with the same training seed and update at 50,
100, 200 and 400. For each comparison, play all four deck and seat crossings
on each of the 16 frozen frontier deals. Count draws as half a point and
record attempted, valid and replayed games for each seed and milestone. Use
Etude's checkpoint clocks to report elapsed training time and the retained
profiler for active update time, host preparation and learner work. These
deals come from the training population. Head-to-head scores measure
relative progress and leave absolute improvement and deck generalization
open. The matches also leave the separate supervised mode-binding criterion
unmeasured.

2026-12-03. The rental allowance increased to USD 4.50 per training run
and USD 20 total, including USD 2 for evaluation. The six-hour window,
worker revision `2dea9c7fc`, seeds, and prediction are unchanged.

Etude submission `bc449ca637d9` assigned all four runs to separate RunPod
L4 rentals at a quoted USD 0.69/hour. All four entered training.

2026-12-03. Both v11 runs stopped during collection. Etude last reported
updates 37 and 53 for seeds 40901 and 40902 and confirmed both rentals had
ended. The native policy rejected the opening and closing structure tokens
for `HybridAnnouncement`, which were absent from the printed and runtime
vocabularies at the frozen revision. Seed 40901 stopped before the first
scheduled checkpoint. Seed 40902 supplied the sole matched checkpoint at
update 50.

## Matched update 50

Scene won 3 of 64 games (4.69%) against v11 at seed 40902. Etude evaluation
`mtg-609-scene-v11-medium-agents-v1-34fb967355b9` played all four deck and
seat crossings of the 16 frozen deals on local CPU. All 64 scheduled games
were attempted, valid and replayed. There were no draws or policy action
cutoffs across 8,945 decisions. The raw checkpoint SHA-256 values are
`1bffc03386d95c41448d3c28aea134e7c90a2b575d0a851b5ed666f0e76ce40d` for Scene
and `4e3ab109c8795a39739ae3b771da7d3ff748cbd60e345a663ddf12ad965fce9b` for v11.
The evaluation tables are in Etude's `r2://manabot/jobs` store. The replay
journals and receipts are under `.runs/mtg-609-r7/medium-output/arena/`.

| Scene input on 3,406 replayed acting decisions | p50 | p95 | Maximum |
| --- | ---: | ---: | ---: |
| Nodes after stacking | 59 | 69 | 102 |
| Nodes with physical stacks expanded | 64 | 79 | 112 |
| Runtime program or edge-literal tokens | 1 | 11 | 144 |
| Legal offers | 3 | 7 | 12 |

Runtime text lengths count each nonempty program and exclude the static
printed catalog. The [SMALL report](tla-scene-v11-small.md#mixed-input-replay)
records the inference cache behavior at fixed weights.

The checkpoints recorded 862.58 active training seconds for Scene and
684.84 for v11 (1.26×). Scene took 1.21× as long per median update and
1.32× as long per learner row across updates 2–50.

| Median over updates 2–50, seed 40902 | Scene | v11 |
| --- | ---: | ---: |
| Active update, seconds | 16.79 | 13.82 |
| Active update per learner row, ms | 5.36 | 4.06 |
| Collection, seconds | 8.08 | 5.28 |
| Native observation encoding, seconds | 0.19 | 0.05 |
| Observation preparation, seconds | 1.74 | 0.64 |
| Collection inference and sampling, seconds | 5.29 | 3.87 |
| Learning, seconds | 9.25 | 8.17 |
| Forward and loss, seconds | 4.10 | 3.61 |
| Backward and clipping, seconds | 4.61 | 3.90 |

Observation preparation and policy inference account for most of the
collection gap. Scene encodes during observation retention. V11 encodes
inside environment stepping. The training profiler excludes rental setup
and follows each policy's own trajectories on its separate L4 host.
The update-400 head-to-head prediction remains unmeasured on both seeds.

## Completion and rental cleanup

| Policy | Seed | Etude outcome | Last reported update | Last raw checkpoint | Active seconds at last report | Rental deleted, UTC |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| Scene | 40901 | Succeeded | 400 | 400 | 5,186.33 | 14:13 |
| Scene | 40902 | Succeeded | 400 | 400 | 9,801.78 | 15:30 |
| v11 | 40901 | Failed | 37 | 0 | 516.30 | 12:56 |
| v11 | 40902 | Failed | 53 | 50 | 713.89 | 12:59 |

All four runs used one attempt, and Etude confirmed deletion of all four
rentals. The runs' cutoff receipts recorded zero overflows and zero dropped
actions in 3,255,848 training decisions.

After RunPod posted the last bill, Etude recorded **USD 2.76** against the
USD 20 experiment limit with no outstanding reservation. Evaluation ran
locally and used no additional rental.

| Scene training through update 400 | Seed 40901 | Seed 40902 |
| --- | ---: | ---: |
| Completed games | 6,714 | 6,421 |
| Learner rows | 979,900 | 1,974,282 |
| Adam steps | 56,076 | 107,750 |
| Median active seconds per update, updates 2–400 | 12.46 | 21.67 |
| Median active ms per learner row, updates 2–400 | 5.25 | 5.00 |

Seed 40902 used 1.89× the active time and processed 2.01× the learner rows
of seed 40901. Their median times per row were close. The raw update-400
checkpoint SHA-256 values are
`ffcba78e465716dde23501a0402f306344c282e8bd8af4c739b7c9df6703abf7` for seed
40901 and `21d215377f2c4dc6d36b9cb7bc434252d601fff3774751b8fae3112fd4c1742a`
for seed 40902.

## Retained Scene endpoints on local CPU

Does Scene improve over its own update-50 checkpoint? We predict that
update 400 will score above 50% head to head on both training seeds. A score
of 50% or less on either seed refutes that prediction. An incomplete panel
leaves that seed unmeasured. The additional rental cap is USD 0.

Score both endpoints against the first-64 heuristic and the retained v11
update-50 checkpoint from seed 40902. Every comparison uses the first eight
original frontier deals and all four deck and seat crossings, for 32 games.
Use Torch float32 on local CPU and retain the Etude match keys and Command
replay results. The endpoint comparisons are on deals from the training
population.

Scene u400 beat its own u50 checkpoint **28 of 32 games on each seed**.
The whole-deal 95% bootstrap intervals are 75.0–96.9% for seed 40901 and
75.0–100% for seed 40902. Scene also gained 10 and 12 wins against the same
v11 u50 checkpoint. Against the versioned first-64 heuristic, Scene won
two games at u400 on seed 40901 and zero on seed 40902.

| Scene seed | u50 vs heuristic | u400 vs heuristic | u50 vs v11 u50@40902 | u400 vs v11 u50@40902 | u400 vs own u50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40901 | 0/32 | 2/32 | 6/32 | 16/32 | 28/32 |
| 40902 | 0/32 | 0/32 | 1/32 | 13/32 | 28/32 |

All 320 scheduled games were attempted, valid and Command-replayed, with
zero draws and zero dropped actions in 45,397 policy decisions. The deal
seeds were 21591000–21591007. The Scene u50 checkpoint for seed 40901 is
`69fadff172cc4f213335c50e45690568ee33b2a32855e95cb3a25606361b1112`.
The other checkpoint digests are recorded above.

The first pass, `mtg-609-scene-medium-endpoints-agents-v1-fbb97490b12a`,
completed the 48 checkpoint-only matches. Its 32 heuristic matches were
rejected before play because the frontier declaration omitted the required
heuristic version. The versioned seating declarations replayed those 32
matches on `native-v4` in
`mtg-609-scene-medium-endpoints-agents-v1-ae0440c75f26`. Etude retained
both attempts in `r2://manabot/jobs` under `mtg-609-scene-v11-medium`.
The [runner](../../scratch/score-scene.py) writes match keys and local
replay receipts under `.runs/mtg-609-r9/`, with `--summarize` reading the
retained results. This pass used no rental.

The self-comparison meets the rerun gate on both seeds. The original
equal-update comparison still has no v11 u400 endpoint. A fresh matched
MEDIUM run can measure relative learning with both arms' own u50 checkpoints,
the same fixed v11 anchor and the versioned heuristic.

## Host preparation before the rental

On the M4 Max with one Torch thread, collect one complete-games rollout with
the w64 Scene arm on CPU from seeds 40902 (weights) and 50902 (collection).
Retain all 2,889 acting rows in their 374 original collection batches, then
shuffle the same rows with seed 609 into 181 learner chunks of up to 16
rows. The node counts were 61 at p50 and 76 at p95. Time seven alternating
warm passes over the same packed inputs on each implementation. All prepared
arrays and action coordinates agreed exactly except for the unused GRU
schedule omitted from the transformer input.

| Host preparation | Before | After | Reduction |
| --- | ---: | ---: | ---: |
| Collection batches | 0.661 s | 0.476 s | 28% |
| Learner chunks | 1.772 s | 1.008 s | 43% |

Preparation builds its encoder's schedule, reuses the installed catalog's
bound word and card indices and gathers native numeric columns by node kind.
The benchmark times NumPy preparation from packed Scene rows. The L4
profiler above covers CUDA training.

## L4 admission on 2026-12-03

Etude validated all four six-hour jobs at revision `2dea9c7fc` and stored
the USD 14 experiment limit. The single-slot Colab L4 preview deferred
pricing until assignment. Colab refused both submissions (`91e7bdbe0e4c`
and `af48ae2840c6`) with an active-session or capacity limit. Etude
confirmed neither submission acquired a machine and reported USD 0
committed for the experiment.

RunPod quoted USD 0.69 per L4 hour, or USD 4.14 for six hours before
startup, above the USD 3 limit per run. Vast returned zero matching L4
offers for both on-demand and spot rentals. Etude could not validate Lium's
inventory reply. Those attempts acquired no machines.
