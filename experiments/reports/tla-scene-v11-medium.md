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
L4 rentals. The availability check quoted USD 0.69/hour. At the first
status check all four machines were starting, with windows ending at
18:58 UTC. Etude subsequently reported all four jobs running. Training
endpoints and final charges are pending.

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
The benchmark times NumPy preparation from packed Scene rows. CUDA transfers,
forwards, backwards and whole updates remain for the L4 comparison.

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
inventory reply. No MEDIUM training job entered the queue. The CUDA timing
ratio, checkpoint scores and replay counts remain unmeasured.
