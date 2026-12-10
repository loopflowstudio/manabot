# Scene throughput and playing strength on the L4

**Eager w64l2 Scene used 0.837× v11's active time per collected row on the
same L4.** Batching numeric readings later made observation preparation
cheaper again. Scene held its own in the available equal-time duels, but
that evidence is thin and both families still trailed the heuristic.
The later Blackwell follow-up measured compiled BF16 collection and a
faster host preparer for w384l8 Scene. On Blackwell and L40S, compiling
Transformer programs in both collection and learning cut steady-state active
time per row by 29–60%. Saving MegaCache once at exit let a fresh Blackwell
process replay all six fixed-input lookups.
[December 8 results](#december-8-compile-transformer-programs)

We separated two questions. First, how much does it cost to process a row
without changing the representation or learning rule? Second, how strong
are checkpoints trained with the same active-time budget? The first needs
same-host profiling. The second also reflects how many decisions the
policies create in their own games.

## Timing

The same-host timing compared three eager scorers on the 16-stream TLA
workload, in two blocks with reversed order. Each arm contributed eight
warm updates and 128 complete games. This is an eager-to-eager comparison,
not a benchmark against the later compiled v11 default.

| Scorer | Active ms/row | Collection prep ms/row | Collection inference and action selection ms/row | Learner forward and loss ms/row | Learner backward and clipping ms/row |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pre-R14 Scene | 4.431 | 0.502 | 1.450 | 1.049 | 1.034 |
| Post-R14 Scene | 3.202 | 0.389 | 0.767 | 0.878 | 0.871 |
| v11 | 3.824 | 0.194 | 1.164 | 0.975 | 1.037 |

Post-R14 Scene cut active time per row by 28% from the earlier Scene scorer,
mostly in collection inference and action selection. Peak CUDA allocation
was 0.089 GiB for matched Scene and 0.360 GiB for v11. The separate
128-row probe was fastest of the tested wider execution limits for both
w64l2 families, at 1.721 ms/row for Scene and 1.760 for v11. Those wider
probes also used a different logical minibatch from the matched recipe.
The matched timing cost approximately USD 0.20.

<a name="december-4-l4-optimization"></a>

## Cheaper preparation without a new model

Batching numeric readings once per live node kind per chunk cut collection
preparation by 23–27% across all six L4 cells. Active time improved in both
block orders in five cells. At w160l8 and 64 rows it was 0.934× eager in
one block and 1.006× in the other. The preparation trial cost an estimated
USD 0.55. Chunk-wide readings now serve collection, learning and checkpoint
evaluation, and the tested old checkpoint round-tripped with identical
CPU logits and values.

| Model | Execution rows | Active ms/row, eager → chunk-wide | Collection prep ms/row, eager → chunk-wide |
| --- | ---: | ---: | ---: |
| w64l2 | 16 | 6.501 → 6.323 | 0.699 → 0.540 |
| w64l2 | 64 | 3.127 → 2.729 | 0.715 → 0.523 |
| w64l2 | 128 | 2.894 → 2.650 | 0.709 → 0.543 |
| w160l8 | 16 | 11.756 → 11.405 | 0.697 → 0.520 |
| w160l8 | 64 | 5.607 → 5.442 | 0.706 → 0.527 |
| w160l8 | 128 | 5.154 → 5.121 | 0.681 → 0.516 |

The original RunPod L4 w64l2 preparation gate passed before and after fused
Adam (maximum critic error 0.001953125). A later Colab L4 check on the
adopted path found pre-Adam value errors of 0.0078125 at w64l2 and 0.0048828125
at w160l8, above the 0.002 tolerance. The discrepancy was not isolated.
On one fixture, substituting the learner's printing vectors removed the
score gap. Disabling cuDNN TF32 nearly eliminated packed-GRU state error,
but w160l8 still had a 0.00390625 value gap even with fixed printing vectors.
Another fixed-input probe traced internal drift to atomic program pooling.
Deterministic accumulation removed that drift, but the ordinary gate still
missed at both widths. A printing-only fix is insufficient.

| Other candidate | Why it did not reach timing |
| --- | --- |
| Compile Scene blocks | On Blackwell, eight w160l8 gradient elements failed the compiled-versus-eager tolerance. The separate eager w160l8 critic gate also reached 0.015625 after Adam. |
| Chunk packed GRU backward | Blackwell BF16 missed the 0.002 bound for w64l2 gradients (0.00400308) and w160l8 values (0.00292969). |
| Broadcast log-count bias in attention | CPU float32 policy gradients differed by up to 5.7220459e-6 against a 1e-6 limit. |
| Assemble FlashAttention keys directly | Blackwell w160l8 post-Adam collection-to-learner value error reached 0.015625 against 0.002. |

## Playing strength at matched time

Two matched seed pairs trained on 134 TLA trophy decks. Scoring used 64
deck-disjoint, closed-decklist TLA deals per matchup, crossed over seats and
deck assignments. The equal-time check picked the latest Scene checkpoint
within 5% of the v11 budget without exceeding it. Intervals resample whole
deals for each fixed seed pair.

| Seed | Comparison | Scene vs v11 | Scene score (95% CI) |
| --- | --- | --- | ---: |
| 60903 | Equal time | u250 vs u200 | 55.5% [50.4, 60.2] |
| 60904 | Equal time | u235 vs u200 | 52.0% [46.5, 57.4] |
| 60904 | Equal time | u480 vs u400 | 51.6% [46.5, 56.2] |
| 60904 | Equal updates | u400 vs u400 | 49.2% [44.9, 53.1] |

For seed 60903, Scene reached only 93.5% of v11's u400 active-time budget,
so there is no late equal-time score. At equal updates, one leg of deal
40939 timed out for that seed. A diagnostic retry exposed a board with 113
opponent permanents against v11's capacity of 96. Replay of an interrupted
leg is not a completed game, so that panel remains incomplete.

Scene's score against `native-v4` rose from 9.0% and 5.5% at u100 to
16.0% and 15.6% at u400. At u400 both families were in the 15.6–16.4%
range. That is progress, not evidence that stronger individual decisions
drove the head-to-head edge. The complete head-to-head panels recorded no
dropped offers or unreadable games. Etude estimated USD 2.36 after training,
including timing and smoke, and scoring ran locally.

## What to keep and when to revisit

The L4 study retained eager Scene kernels and identified the wide BF16
critic gap (MTG-744). The Blackwell follow-up below revisits compilation
and preparation for w384l8. For playing strength, use more seeds and complete late-budget
pairs before treating the early equal-time edge as a general advantage.

The [declaration](../tla_scene_throughput.py) carries the timing configuration.
With the editorial Etude SDK installed, render the sealed strength tables
with the read-only scorer.

```sh
doppler run -p manabot -c prd -- \
  uv run --no-sync python -m experiments.tla_scene_throughput \
  --source r2://manabot/jobs/tla_scene_throughput
```

## Blackwell collection follow-up

### Inductor on the prepared Scene board scorer

Exploratory. On seven concurrent jobs sharing one Blackwell (`06493130e705`,
commit `692e7b645c4b`, single writer per job, zero eval share, exact
`active_s == collection + learning`), the warm wall-clock overlap window
(`2026-12-06T23:27:19Z`–`23:53:16Z`) gives:

- `v11-w384l8-control` (u4–58, 55 updates): **0.618 ms/decision** ratio of
  sums (median 0.567, range 0.505–1.689; collection 0.333, `collect/model`
  0.070, `collect/prep` 0.058, learning 0.285). Updates u4 (36.3 s learn),
  u9 (83.2 s learn), and u10 (37.2 s collect) still include late Inductor
  recompilation spikes (`shared_effects.py` hit `recompile_limit=8` at
  `23:26:48Z`). Post-u10 (`u11–58`, 48 updates), settled v11 runs at
  **0.575 ms/decision** (median 0.563; collection 0.327, `collect/model`
  0.070, `collect/prep` 0.057, learning 0.248).
- `scene-w384l8-p2-m4` (u14–48, 35 updates): **0.930 ms/decision** (median
  0.916, range 0.811–1.084; 1.50× vs v11 u4–58, 1.62× vs settled v11 u11–58).
  Collection 0.745 (`collect/model` 0.337, `collect/prep` 0.198, encoding
  0.065, stepping 0.086); learning 0.185 (`learn/prep_and_transfer` 0.065).
- `scene-w384l8-p6-m4` (u12–46, 35 updates): **1.143 ms/decision** (median
  1.129, range 0.961–1.481; 1.85× vs v11 u4–58, 1.99× vs settled v11 u11–58).
  Collection 0.902 (`collect/model` 0.469, `collect/prep` 0.200, encoding
  0.064, stepping 0.103); learning 0.242 (`learn/prep_and_transfer` 0.066).

Models, execution row limits (`v11` 512 / unsplit collection vs Scene 256),
and self-play trajectories differ, and the packed host has no solo control,
so this gap does not estimate a compile speedup. It does show two dominant
unoptimized Scene costs totaling 64% of active time: `collect/model` (36–41%,
4.8×–6.7× v11) and preparation (`collect/prep` + `learn/prep_and_transfer`,
23–28%, 3.4× v11).

The trial at `719fbe6ae6` compiled only the prepared board scorer during CUDA
collection (`MANABOT_TORCH_COMPILE=1`). Printing encodes, learner execution,
and default Scene execution stayed eager. The one-attempt probe had a USD 3
cap including setup. Its pre-timing gate compared compiled and eager BF16
scores on identical prepared inputs, applying the `0.002` absolute critic
bound on the cold 16-row batch (and `1e-2` on regrouped and warm checks).

On December 7 UTC, Etude ran `scene_collection_probe/matched@40902` from
source snapshot `a2467b216780` on RTX PRO 6000 Blackwell Server Edition
(`114c5730b39b`, `GPU-ecdb0cf0-00d7-cb3a-3bc9-1f8bbce329e2`, AMD EPYC 9555,
`cpu.max=2720000 100000`, Torch `2.15.0+cu132`, Etude `0.5.1`; launch
`dbb5c8c486cc`, attempt `42ad43d39d66`). The p2 fixture passed before and
after one fused Adam step, including checkpoint reopen (`sha256`
`4aecb9d8...`): same-input critic error was `0.00192294` (Adam=0) and
`0.00196362` (Adam=1) on the full 16-row batch, `0.00236326` (Adam=0) and
`0.00088978` (Adam=1) regrouped, legal log-probability error stayed `0`–`9.07e-5`,
and Dynamo captured two unique graphs (separating the single-row attention
branch) with zero graph breaks. The p6 cold full batch stopped before Adam
and before calling `report_critic_roundoff`: all 16 tiled rows (8 copies of
2 observations) exceeded `0.002` with maximum critic difference `0.00235331`,
while legal log-probability error was `0.00002289` and Dynamo captured one
compiled graph with zero graph breaks (`fxgraph_cache_hit=1`,
`autograd_cache_hit=1`, `fail_on_recompile_limit_hit=True`).

The first gate was inconclusive. Eager p6 BF16 already differed from float32
by `0.00215654` before Adam and `0.00235367` after it in the allocation logs
at `692e7b645c4b`. Regrouping eager p6 changed its critic by `0.00340764`.
Compiled v11 also showed kernel-dependent critic differences of `0.00391`
against eager BF16 and `0.00446` against float32 (`tla_compile.md`).
The stop preceded the float32 comparison, preparation profile and timing cells.

Both gate logs and host details are in the run's `receipts.tar.gz`
(SHA-256 `c253bc1e9fc291d269df43449630de7f23afa76fe5ba50444b44b9adcd116b20`).
Etude reported about USD 0.15 for the rental and confirmed deletion of
`bench-rp-pro6000-5ea7fbdb6d14` at 00:31 UTC.

#### Follow-up on Blackwell

The follow-up keeps the `0.002` legal log-probability bound and uses the
existing `0.01` BF16 critic tolerance when eager and compiled kernels differ.
The eager same-kernel check is unchanged. It logs each scorer against the same
float32 reference and compares compiled collection to the eager learner before
and after fused Adam. Checkpoints still reopen with the eager model.

The first follow-up (`aa43142d45a6`, launch `bfd5fcb8f649`, attempt
`ab1fe7ff212e`) stopped before profiling or parity. The pinned Etude 0.5.1
worker rejected `etude train --source`. The receipt SHA-256 is
`6c5d9b8857f66a8687b600d163a257cfa2b471e4002af9320fe2f4d8c8fdb205`.
Etude estimated USD 0.19 for the machine and confirmed deletion. The corrected
launch uses `ETUDE_TRACK_DIR`. A two-stream CPU smoke on the same TLA corpus
wrote a preparation profile, the timed row, the per-tensor hashes, and the
completed-game ledger before renting again.

The corrected `scene_collection_probe_cells/matched@40902` ran snapshot
`9b68ecdcd97a` on one RTX PRO 6000 Blackwell (`21cbb40a6a91`,
`GPU-7dfe769e-24ab-5ad2-dc14-14e4d4f3eb5a`, AMD EPYC 9554 with
`cpu.max=2720000 100000` and `memory.max=188 GB`, driver `595.112.07`, CUDA
`13.2`, Torch `2.15.0+cu132`, Etude `0.5.1`, engine SHA-256 `33debdd8...`,
lock SHA-256 `a973f2c4...`, launch `d5b9467429db`, attempt `3129beb3073d`).
It kept the frozen TLA corpus (`fcf307a5...`) and 256 streams with zero eval
share and exact `coordinates/training_seconds == sum(collection + learning)` in
every cell. Nine three-update cells sealed timing and terminal digests. The
37.5-minute harness timeout interrupted the tenth cell, the second v11
control, before it sealed. The first v11 control hit `recompile_limit=8` during
u3 learning (`lrn` jumped 13.45 → 31.39 s). Use its two post-u1 readings as a
short observed range, not a settled baseline. Physical-host `host_load_1m`
ranged 6.8–97.6 across cells (peaking in cells 3, 6, 8, and 9), though CPU
phases varied by ≤6% and p2 block ratios were nearly identical (`0.809×` and
`0.813×`). The full receipt SHA-256 is
`000520e58ba4275ab4bbc5d3efde8cae263724e8d18d2a755341e5744539eb9e`.

Both Scene widths passed before and after fused Adam and reopened their
checkpoints. In the fixed-input comparison the maximum legal log-probability
error was `0.00008142` for p2 and `0.00006115` for p6. Maximum critic error
was `0.002363` and `0.002353`, respectively. Against the real eager learner,
compiled collection differed by at most `0.001964` on the p2 critic and
`0.002353` on p6. The original p6 cutoff missed ordinary kernel roundoff.
On that same cold input, the p6 critic was **closer** to float32 when
compiled (`0.001021` vs eager `0.002156`). Across all fixture cache and
regrouping cases, the compiled critic's maximum float32 distance was
`0.002348` for p2 and `0.002300` for p6. Each full-workload compiled Scene cell
captured six graphs with no graph breaks or recompile-limit hits; all five
recompiles occurred in u1 (zero in u2–u3). However, those six graphs come from
a `2 × 3` Cartesian product (`node_offsets.shape[0] == 2` × Dynamo 0/1/2+
specialization on `scene.node_values[2].size()[0]`), consuming 6 of 8 default
`recompile_limit` slots across four node-kind value tensors, and
`SceneInference.score_board` persists MegaCache after only the first graph.

Rates below are ratios of sums over updates 2–3 in each sealed process, in
milliseconds per environment decision (with collection model also reported in
milliseconds per vector step / inference call, since idle-tail length shifts
decisions per step). The timed cells used the original host preparer. Update 1
is excluded to show the post-warmup rate, not to assert steady state. Both
Scene timings have two interleaved processes per mode (four post-u1 updates).

| Scorer | Decisions/step | Active ms/dec (block spread) | Collection | Step / encode | Collection model (ms/step) | Collection prep | Learning (prep & transfer) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v11 w384l8 compiled (one cell) | 98.0 | 0.746 (0.600–0.897) | 0.359 | 0.090 / 0.030 | 0.156 (15.32) | 0.047 | 0.387 (0.015) |
| Scene w384l8 p2 eager | 96.1 | 0.797 (0.816 / 0.777) | 0.634 | 0.085 / 0.061 | 0.272 (26.15) | 0.180 | 0.163 (0.058) |
| Scene w384l8 p2 compiled | 99.5 | **0.646** (0.660 / 0.632) | 0.476 | 0.084 / 0.061 | 0.097 (9.64) | 0.182 | 0.170 (0.067) |
| Scene w384l8 p6 eager | 59.8 | 1.195 (1.148 / 1.243) | 0.979 | 0.096 / 0.069 | 0.570 (34.06) | 0.194 | 0.215 (0.066) |
| Scene w384l8 p6 compiled | 95.1 | **0.814** (0.790 / 0.841) | 0.589 | 0.092 / 0.066 | 0.204 (19.43) | 0.190 | 0.226 (0.075) |

Receipt audit separates real board-scorer speedups from trajectory-tail noise
at p6:

- **p2 (matched rows/call: 96.1 vs 99.5 decisions/step).** Board compilation
  cut collection model time by **63.1% per call** (`26.15 → 9.64 ms/step`,
  2.71×; 64.4% per decision) and active time by **19.0%** (`0.797 → 0.646
  ms/decision`, block ratios `0.809×` and `0.813×`, per-update spread eager
  `0.768–0.824` vs compiled `0.627–0.697`).
- **p6 (unmatched rows/call: eager 59.8 vs compiled 95.1 decisions/step).**
  Both eager p6 cells drew long tail games in u3 (967 and 1,199 steps; 78.0%
  and 83.7% idle slots vs compiled's 467–608 steps and 56.9–67.7% idle). The
  real per-call collection model reduction is **43.0%** (`34.06 → 19.43
  ms/step`, 1.75×; B1 `36.36 → 19.03`, B2 `32.19 → 19.87`), not 64%. At
  compiled p6's 95.1 decisions/step, eager's 34.06 ms/step projects to 0.358
  ms/decision for model (saving ~0.154 ms/decision), or **~16% active-time
  reduction** (`~0.97 → 0.814 ms/decision`), not 32%.
- **Cold vs warm-disk-cache u1 cost.** All ten cells shared
  `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR`. Only Cell 3 (`p2:1`) ran cold
  (`fxgraph_cache_miss=6`, `u1=2.368 ms/decision`, +84.7 s vs eager, payback
  ~10–11 updates at ~8–8.6 s/update saved). Cell 4 (`p6:1`) hit Cell 3's
  identical-board FX cache (`fxgraph_cache_hit=6`, `u1=1.572`, +28.4 s), and
  repeated cells 7–8 hit both Inductor and autograd caches (`u1=1.404` /
  `1.204`, +18–19 s, payback ~2–3 updates).
- **Remaining bottlenecks and v11 gap.** Against v11's faster post-u1 update
  (`0.600`), compiled solo p2 is 1.08× and p6 is 1.36×; neither settled nor
  packed v11 equivalence is established, and solo w384l8 results do not
  extrapolate across the model ladder or to L4/L40S/packed hosts. Two large
  Scene bottlenecks remain:
  1. **Host preparation** (`collect/prep` + `learn/prep_and_transfer`):
     **0.249 ms/decision at p2 (39% of active time)** and **0.265 ms/decision
     at p6 (33%)**, 4.0×–4.3× v11's 0.062. The bulk-int patch trims ~11% of
     host prep (~0.02–0.03 ms/decision), leaving ~0.22–0.24 ms/decision in
     per-row Python `prepare_nodes` / `ProgramRanges` / `pack_nodes` loops
     (17.2 s of 23.8 s in `preparation.log`, with 11.9M `list.append` and
     876k `np.array` calls).
  2. **Eager, uncached `encode_programs` during collection:** compiled p6 is
     still **+9.8 ms/step** slower than compiled p2 (`19.43` vs `9.64 ms/step`,
     ~0.10 ms/decision, half of compiled p6's `collect/model`) despite sharing
     the exact same compiled 8-layer `_score_board`. On captured 234-row
     `prep-rows-8.npz`, `encode_program_tokens` re-runs **320 non-printing /
     sub-span sequences (10,998 tokens, max length 369)** eagerly through the
     6-layer program Transformer (44% exact sequence overlap even between two
     captures `prep-rows-7` and `prep-rows-8`).

Raw, EMA, and Adam tensor hashes and terminal game-ledger hashes differed
between eager and compiled cells, and also between same-mode eager repeats
(consistent with CUDA `index_add` non-determinism). Across all nine sealed
cells there were zero nonfinite counts, zero rejected or skipped steps, zero
legal underflows, and 772–775 complete games per cell with zero resource-limit
games; max behavior log-ratio error was `0.00175–0.00228` (p2 compiled) vs
`0.00195–0.00196` (p2 eager) and `0.00088–0.00149` (p6 compiled) vs
`0.00101–0.00136` (p6 eager), all below v11's `0.00391`. The matched runs
establish speed and bounded fixed-input numerical error, not bitwise training
equivalence or equal playing strength. Default CUDA BF16 Scene collection to
the compiled board scorer (`manabot/backends/torch/collection.py`). Learners,
CPU/MPS, and CUDA float32 remain eager. `MANABOT_TORCH_COMPILE=0` and
`eager_forward()` still select an eager comparison.

The untimed p6 preparation trace recorded 58,413 decisions over 828 forwards.
Within the instrumented 23.8 seconds, `prepare_nodes` accounted for 17.2
seconds including callees (8.00 s self time), with 2.81 seconds in
`ProgramRanges.native_reference`, 2.47 seconds in `ProgramRanges.table`, 1.99
seconds in `ProgramRanges.printing`, and 0.95 seconds in `pack_nodes` outside
that call. Converting native columns to Python integers in bulk before program
and word lookups produced 37 identical arrays per captured batch at eight sizes
from 2 to 234 rows (committed `manabot/scene/input.py` matches the benchmarked
script). The interleaved host replay was **10.3–18.8% cheaper** in every bucket
(`0.812×–0.897×`), including 33.41 vs 37.50 ms at 234 rows. Promote that
preparation change independently. The comparison excludes transfer and does not
measure the combined training rate after enabling both defaults.

Etude confirmed the last machine was deleted at 01:44 UTC and estimated
USD 1.79 for it, about USD 2.13 across the three probes.

#### December 6 host preparation replay

The Scene preparer now assembles node columns and rebases graph joins across
the selected chunk, instead of building one prepared graph per decision and
then concatenating them. It reads only selected native value slices and still
interns program and printing references in decision order. Collection and
learning use the same implementation.

An interleaved ABBA host-only replay (`old, new, new, old` × 5 rounds of four
calls after one warmup call) on an Apple M4 Max compared against the
bulk-integer preparer at `e9c328c7a3`. All 37 prepared arrays, dtypes and
checked schedule metadata matched on each of the eight Blackwell captures
from the receipt above. Median preparation time fell from 39.00 to 25.55 ms
at 234 rows (−34.5%) and from 32.29 to 22.37 ms at 128 rows (−30.7%). It
fell by 14.9–39.2% at 4–64 rows, and was unchanged at two rows (2.09 vs
2.07 ms). The log retained medians only without per-sample spread or host
load, and measures host preparation excluding transfer, Linux/EPYC CPU
behavior, and model execution. Keep the vectorized default. Combined
Blackwell throughput and the gap to a settled v11 control are still
unmeasured.

A separate paired CPU smoke ran a complete two-stream update of the tiny
Gray Ogre fixture (seed 609, width 16, one board layer; `host_load_1m` 23.2
and 24.8). Both arms collected 185 decisions across two games and took 41
optimizer steps. All 507 saved tensor digests (84 raw, 84 EMA, 337 learner,
2 sampling) plus game outcome and settings digests matched identically. The
first arm also paid cold engine and framework costs, so its per-phase
timings are a smoke receipt, not a throughput estimate.

Post-vectorization `cProfile` on the 234-row Blackwell capture
(`prep-rows-8.npz`, 20 calls = 28.9 ms/chunk, ~159k Python calls/chunk on
M4 Max) shows substantial residual Python overhead in `manabot/scene/input.py`:
`prepare_graph` accounts for 82.6% of total time — including list
`extend`/`append` and generator expressions (32.5%), `ProgramRanges.native_reference`
(19.5%, 7.7k calls/chunk), `ProgramRanges.printing` (13.6%, 10.7k calls/chunk),
and NumPy `_promote_fields` (9.8%, 466 calls/chunk from concatenating 234
structured-array slices of one `PackedScenes` batch) — while
`ProgramRanges.table` accounts for 16.9% (including 10.7% in uncached
`ProgramCatalog.bind`).

#### December 7 runtime program cache

Keep runtime program encoding uncached. The trial held pooled vectors from the
previous collection chunk, keyed by the full expanded program and span. It
repacked only the misses and restored the original row order before scoring.
Printing caching was unchanged. The 128- and 234-decision captures share 141 of
the larger batch's 323 contextual spans. Those hits avoided 3,483 of 10,998
contextual tokens, since a new span can still require encoding its full program.

Paired CUDA BF16 replay on one L40S (`0e81c1d77f2f`, SM 8.9, Torch
`2.15.0+cu132`, single attempt `9b5ba9dfb863`; GPU UUID not logged), using
the retained Blackwell TLA captures and w384l8 m4 at each program depth.
Each number is the median (and min–max spread) of four alternating
interleaved replays after discarding the first pair, with CUDA
synchronization bracketing each call. The timer includes host preparation
(with the vectorized preparer active), device transfer, and runtime and
printing program encoding for the 234-decision batch. It excludes the board
scorer, action selection, and learning.

| Previous chunk | p2 uncached → trial (post-warmup range) | p6 uncached → trial (post-warmup range) |
| --- | ---: | ---: |
| None | 47.22 → 47.40 ms (`46.52–58.84` vs `46.75–51.05`) | 79.56 → 79.65 ms (`79.18–79.79` vs `79.43–80.10`) |
| 128-decision capture | 31.76 → 35.65 ms (+12.3%, `31.65–31.90` vs `35.43–35.89`) | 49.15 → 53.25 ms (+8.4%, `49.10–49.28` vs `52.97–55.86`) |
| Identical 234-decision capture | 26.28 → 22.28 ms (−15.2%, `26.25–26.50` vs `22.17–22.46`) | 35.61 → 23.06 ms (−35.3%, `35.47–35.69` vs `22.95–23.34`) |

Because priming also warms the printing cache, the identical-capture row
isolates steady-state (printing-warm) cost on L40S at 234 rows: the
zero-encode trial spends ~22.3–23.1 ms in vectorized host preparation,
transfer, and cache lookup, while uncached adds ~4.0 ms at p2 and ~12.5 ms
at p6 for eager runtime `encode_programs` (+8.5 ms p6-vs-p2 gap on L40S,
consistent with the +9.8 ms/step gap on Blackwell). In the mixed partial
case, per-chunk cache keying and repacking added ~4 ms of CPU overhead,
producing non-overlapping slowdowns in all four post-warmup pairs at both
depths.

On the same GPU, both depths passed cold, partial and warm collection-to-learner
parity before and after a fused Adam step, then reopened the updated checkpoint.
Across the full and regrouped cases, legal log-probability errors were at most
0.0000927 (`9.27e-5`) and critic errors at most 0.00318 (`3.18e-3`); max
program-embedding delta in the timed replay was `<= 9.54e-7`. The mixed-cache
path lost time even with meaningful token reuse. The identical replay skips
encoding but does not establish that full hits are common in live collection.
Neither the capture replay nor the parity fixture measures packed training or
the 1.15× target against a settled v11 control.

Etude `scene_runtime_cache_probe/matched@40902` froze the trial and both captures
in `770d5ef11bc8`. The probe was quoted at USD 0.53 with a USD 0.72 cap. Its
outputs `p2.log`, `p6.log`, and `measure.log` contain the parity and paired
timing receipts.

### One compiled graph per attention path across node-kind counts

Exploratory same-host sequential replay on an L40S (`f1a736e2a2a1`, Torch
`2.15.0+cu132`, attempt `5ea22ab8cc8f`; GPU UUID not logged), with the same
w384l8-p6-m4 weights and CUDA BF16 board inputs. One and two native games
exercise the dense and jagged attention paths. Within each case, vary the
number of numeric rows for one node kind (0, 1, 4) by reassigning existing
rows without changing edges, attention sequences, or action slots. The trial
marks each kind's numeric matrix and its scatter destinations as sharing a
runtime row count. It changes neither the prepared layout nor eager execution.

| Scorer | Dynamo graphs | First call across all six shapes | Median warm board call (6-shape range) |
| --- | ---: | ---: | ---: |
| Unmarked, cold | 6 | 144.77 s | 3.477 ms (`3.443–3.761`) |
| Marked, cold | 2 | 58.43 s | 3.492 ms (`3.431–3.831`) |
| Marked, fresh process with MegaCache | 2 | 38.81 s | 3.511 ms (`3.433–3.529`) |

Cold wall time sums the first calls for all shapes, including Inductor and
the first cache write. Warm time takes the median of the six per-shape
medians (five synchronized calls each). The three modes ran sequentially in
separate subprocesses rather than interleaved, and `cold` saw `3.831/3.767 ms`
on `games=2 rows=0/1` before settling to `3.484 ms` at `rows=4` (`3.507–3.524 ms`
in `replay`), so warm latency is near parity within tiny-batch sequential
noise. No cell had graph breaks. Against eager BF16, the marked scorer's
maximum legal log-probability and critic errors were `0.0000254` and `0.00242`,
the same maxima as the unmarked scorer. Its critic was within `0.00236`
(`0.0023605`) of the float32 board reference, closer than eager BF16's
`0.00290` (`0.0028993`). This 1–2 game board-only fixture does not test
post-Adam collection-to-learner parity, the earlier Blackwell full-update
cold surcharge, 256-stream warm latency, or packed training throughput.

MegaCache loaded 54 artifacts into empty Inductor and Triton cache
directories. The two-game graph hit both the AOT and FX caches (`9.36 s` vs
`27.96 s` cold). The single-game graph still rebuilt, taking `29.44 s` versus
`30.45 s` cold. Cache replay is partial even though the cold process saved
both graphs before exit. Keep the shape annotation in the compiled collection
path. Time the combined defaults at p2 and p6 against a settled v11 control
before claiming the 1.15× target.

Etude `scene_column_shape_probe/matched@40902` froze the probe in
`47156e9942d6` and delivered `before.log`, `cold.log`, and `replay.log`
(all three SHA-256 verified against `out.json`: `f0a0c60f...`, `cc5a24ef...`,
`b710c983...`). It quoted USD 0.53 against a USD 0.64 cap.

### Packed Blackwell comparison stopped at host memory pressure

The follow-up `scene_collection_packed_probe/matched@40902` (snapshot
`eda0bd449f15`, attempt `16552f92e9ce`) joined the existing
`rp-pro6000-s8-da31f16992f9` Blackwell (`06493130e705`). Etude quoted USD
0.18 against a USD 0.45 cap. Slot admission did not account for available
host memory. The new process overlapped seven existing training jobs on the
64 GB minimum template; two co-located jobs exited 137 and the host's cgroup
recorded two OOM kills. The probe was cancelled (`exit_code=-15`, `out.json`
sealed zero files) and its remaining processes were stopped. No new machine
was rented. An open GPU slot does not establish enough host memory for
another training process and its cold compiler workers.

The v11 control completed six updates on live disk before cancellation
(`rows == environment_decisions == 173,754` across u4–u6, exact
`coordinates/training_seconds == collection + learning` on every update,
zero eval share, zero nonfinite/skipped/rejected steps). Updates 4–6 took
0.611 active ms/decision (0.554–0.683 across updates), or 66.74 ms/vector
step at 109.28 decisions/step. Dynamo hit the limit in the shared-effects
frame during update 5; the one full update after that event (u6) took 0.592
ms/decision and 66.14 ms/step. However, `host_load_1m` dropped monotonically
from `29.13` (u1) → `20.58` (u2) → `14.66` (u3) → `13.96` (u4) → `12.98`
(u5) → `12.18` (u6) as the two co-located jobs died on OOM, so these
unsealed readings reflect shrinking, unstable occupancy rather than steady
7–8 slot packing. In addition, the probe script scheduled a single
non-interleaved sequence (`v11 → p2:1 → p6:1 → p6:0 → p2:0`) without a
reversed second block. The probe stopped during the first compiled Scene
cell. Neither depth has matched throughput evidence for the combined
defaults, and the earlier solo Blackwell probe's second v11 control never
sealed. Cumulative launcher estimates across Passes 1–3 total ~USD 2.48–2.60
of the USD 3.00 Task cap. The 1.15× target and generalization beyond w384l8
remain unverified. Keep the separately verified defaults, avoid
`rp-pro6000-s8-da31f16992f9` while MTG-785 jobs run, and use an isolated or
RAM-headroom-verified host with a two-block interleaved schedule for the
next matched CUDA run.

### Contiguous host preparation and bounded token binding

The native writer appends each decision's graph together. Read a view over
consecutive rows from the same owner, without NumPy promoting and copying the
structured slices. Keep rebasing disjoint, reordered, or mixed-owner rows in
requested order. Intern full programs, edge spans and labels at their first use
with chunk-local lookups. Reuse only the integer word and number bindings of
recent runtime programs (2,048 entries per catalog). The policy still encodes
runtime programs with current weights on every call.

Host-only replay on the same M4 Max compared the candidate (`5cb7dbee31`) with
the vectorized preparer at `31762bdfe1`. Each fixed-shape sample averaged four
consecutive calls across five ABBA blocks (10 samples/arm); the warm fixed-shape
pass kept `bind_runtime` populated from the preceding parity check (100% cache
hit), while the cold pass cleared `bind_runtime` before every call. The
eight-shape ladder (2, 4, 5, 16, 32, 64, 128, 234 rows) used six interleaved
ABBA/BAAB blocks (12 samples/arm) and cleared `bind_runtime` before every
candidate ladder. Times are medians with min–max ranges in milliseconds; the
ladder sums all eight captures.

| Workload | Baseline wall | Candidate wall | Baseline CPU | Candidate CPU |
| --- | ---: | ---: | ---: | ---: |
| 234 rows, warm binding | 52.70 (24.98–74.70) | 32.34 (10.40–63.53) | 36.57 (21.93–47.83) | 23.57 (10.37–48.69) |
| 234 rows, binding cleared each call | 41.78 (32.31–108.18) | 34.14 (14.90–60.19) | 36.18 (25.13–59.18) | 27.85 (12.94–45.02) |
| Eight-shape ladder | 150.62 (114.58–223.74) | 122.87 (72.30–268.72) | 102.27 (97.47–109.99) | 72.52 (62.99–83.53) |

Receipt audit separates the clean ladder CPU gain from heavy local contention
(`host_load_1m` 44.49 / 43.41 in the paired smoke; 13,495 involuntary context
switches in the fixed-shape sweep, causing 3–6× wall and up to 4.7× `process_time`
swings from Apple Silicon P/E-core scheduling):

- **Eight-shape ladder (primary signal).** Process CPU time fell **29.1%**
  (`102.27 → 72.52 ms`) with **zero sample overlap** across all 12 pairs
  (`62.99–83.53` vs `97.47–109.99 ms`) and **6/6 block wins** (block CPU ratios
  `0.668×–0.754×`). Wall time fell **18.4%** (`150.62 → 122.87 ms`, 5/6 block
  wins, block ratios `0.630×–1.120×`); the lone wall loss in block 2 came from a
  `268.72 ms` wall spike whose CPU time was `69.98` vs `103.10 ms`. Each ladder
  recorded `662` hits and `523` misses (`55.9%` within-ladder reuse across 1,185
  runtime bindings), which does not establish live collection hit rates.
- **Fixed-shape captures (2–234 rows).** Warm-binding CPU medians fell in every
  bucket (`−7.7%` to `−43.3%`, winning `3/5–5/5` CPU blocks), including 2 rows
  (`1.91 → 1.35 ms`, 5/5), 64 rows (`11.74 → 8.28 ms`, 4/5), 128 rows
  (`17.53 → 16.18 ms`, 3/5), and 234 rows (`36.57 → 23.57 ms`, 4/5). Cold-binding
  234-row CPU median fell `23.0%` (`36.18 → 27.85 ms`, 3/5 CPU blocks, 2/5 wall
  blocks). Wide fixed-shape wall spreads do not establish a ≤15 ms target; keep
  the default based on the zero-overlap ladder CPU result rather than
  extrapolating fixed-shape wall medians to Linux/EPYC training.
- **Residual host-prep profile.** Post-change `cProfile` on the 234-row Blackwell
  capture (`prep-rows-8.npz`, 20 calls on M4 Max at `host_load_1m ~ 40.4`) shows
  total Python calls fell from ~159k to ~77.1k/chunk warm (~99.9k cold). With
  warm bindings, `prepare_graph` accounts for **88.4%** of `prepare_rows`
  (dominated by per-scene loops, `dict.get` 20k/chunk, `list.append`/`extend`
  23.2k/chunk, `full_reference` 6.9k/chunk, `.tolist()` 2.5k/chunk,
  `ProgramRanges.reference` 15.5%, and `PackedScenes.program` 7.5%) and
  `ProgramRanges.table` accounts for **10.4%** (**24.7%** cold, with `bind` at
  16.2%). Further material host-prep reductions would likely require moving graph
  and program-table assembly to Rust (`managym`) rather than additional Python
  micro-optimizations.

All 37 arrays, dtypes, and schedule metadata matched exactly on each of the
eight Blackwell captures. The reduced two-stream CPU update played two games and
185 decisions per arm (41 optimizer steps, 47 exposures), with 507 identical
tensor digests (84 raw, 84 EMA, 337 learner, 2 sampling) and identical
`game_outcomes` and `game_settings` hashes; its timings are smoke provenance
only because the baseline ran first in the same process and paid cold encoding
cost (`0.247` vs `0.030 s`). Focused tests (`tests/model/test_scene_vector.py`,
`tests/model/test_scene_compile.py`, 14 passed) verify nonzero-offset contiguous
slices against mixed owners in both card-frame layouts.

#### Scene collection status and deferred checks

The December 7 defaults compiled the CUDA BF16 board scorer with dynamic
node-kind counts and used contiguous native slices and integer token bindings
for host preparation. Runtime program embeddings were eager and uncached in
that baseline.

At that point a two-block comparison against settled v11 with measured host
RAM headroom, 256-stream post-Adam parity, and single-game MegaCache replay
with dynamic node-kind counts were outstanding. The solo Blackwell timings
covered w384l8 p2/p6 with the original host preparer.

The follow-up below isolates the effect of compiling programs with the same
host preparer in every Scene arm.

### December 8 compile Transformer programs

Compiling both paths cut active milliseconds per training row by **29–60%**
versus board-only compilation in all eight matched pairs. Compiling only
collection improved its model time in every pair, but total active time
regressed in two. The learner is the useful addition. Enable both paths by
default for CUDA BF16 Scene Transformer training. The original zero-miss
startup check failed, and the fixed-input Blackwell follow-up verified the
exit-only MegaCache writer before promotion.

This exploratory probe used one exclusive RTX PRO 6000 Blackwell and one
exclusive L40S, CUDA BF16, the same seed, 16 streams, and 16 collection and
learner execution rows. The Scene timing arms used LayerNorm/ReLU and differed
only in whether runtime programs and card rules were compiled in collection
and learning. Board scoring was compiled for collection only in every Scene
arm. Each reading was a fresh process with six updates. The first block started
cold, and the second reversed the order and reused only that arm's MegaCache
with fresh Inductor and Triton cache directories. Active time is collection plus
learning divided by recorded training rows, taking the median of updates 3–6.
The two numbers in each cell are the cold-start block and the reversed replay
block. Both exclude startup from the steady-state measurement.

| GPU | Scene shape | Board only, ms/row | + Collection programs | + Collection and learner programs | Both vs board only |
| --- | --- | ---: | ---: | ---: | ---: |
| Blackwell | w256l8-p4 | 5.763 / 6.847 | 6.970 / 6.086 | 4.074 / 3.308 | −29.3% / −51.7% |
| Blackwell | w384l8-p6 | 9.261 / 8.249 | 8.495 / 7.219 | 3.747 / 4.338 | −59.5% / −47.4% |
| L40S | w256l8-p4 | 12.117 / 11.571 | 7.588 / 9.573 | 5.221 / 7.488 | −56.9% / −35.3% |
| L40S | w384l8-p6 | 13.210 / 10.905 | 12.918 / 13.115 | 6.687 / 5.770 | −49.4% / −47.1% |

Adding learner program compilation to the collection-only arm cut active time
by 22–56%. The phase timings show why collection alone is a poor substitute.
On the L40S w384l8-p6 replay, collection model time fell from 3.20 to 0.85
ms/row with collection-only compilation, while learner forward and loss rose
from 2.93 to 5.01 and backward and clipping rose from 3.74 to 6.05 ms/row.
Compiling both held collection model time at 0.86 and brought those learner
phases down to 1.67 and 2.18 ms/row. Collection preparation stayed between
0.13 and 0.15 ms/row across those three arms. The phase medians are measured
separately and need not add to the median active time. These are live self-play
phase totals, not a fixed-input profile of `ProgramBlock`.

The stabilized w384l8 v11 reference measured 6.680 / 6.908 ms/row on Blackwell
and 11.123 / 13.428 on L40S. Its shared effect encoder hit Dynamo's recompile
limit in both blocks on both GPUs. Treat it as a workload reference, not a
fully compiled v11 ceiling or a matched playing-strength result.

| GPU | Scene shape | Board only, u1 active s | Collection, u1 active s | Both, u1 active s | Both, u1 collection s | Both, replay FX hit/miss/bypass |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Blackwell | w256l8-p4 | 45.3 / 38.6 | 60.2 / 49.0 | 70.6 / 69.6 | 54.4 / 55.4 | 0/5/0 |
| Blackwell | w384l8-p6 | 48.1 / 41.9 | 62.2 / 48.7 | 73.6 / 48.2 | 55.1 / 42.2 | 2/3/0 |
| L40S | w256l8-p4 | 67.1 / 56.5 | 89.0 / 72.0 | 104.3 / 71.4 | 79.8 / 62.9 | 2/3/0 |
| L40S | w384l8-p6 | 71.1 / 68.5 | 91.8 / 73.0 | 108.1 / 72.6 | 80.6 / 63.6 | 2/3/0 |

The combined arm added 25–37 seconds of active time on the cold first update
and 4–31 seconds on replay versus board-only. The warm first collection had
FX hits in three of four combined cells, but still had three FX misses in
each. Blackwell w256l8-p4 missed all five lookups. All collection-only replay
cells had 2 hits and 3 misses, and all board-only replay cells had 1 hit and 1
miss. That ruled out zero-miss replay with the original cache writer.

The fixed-input CPU follow-up isolated the loss to repeated MegaCache
serialization in the same process. Torch 2.15 appended chunks on each save
but restored only the last chunk for each artifact type. With one snapshot
at normal process exit, a second process with empty Inductor and Triton
directories hit both board shapes and both program paths, including learner
backward, with zero FX misses.

The fixed-input CUDA follow-up on Blackwell replayed all six FX lookups from
MegaCache alone with fresh Inductor and Triton cache directories. Collection
had four hits and no misses or bypasses, going from 31.79 to 8.40 seconds.
Learner forward and backward had two hits and no misses or bypasses, going
from 11.15 to 1.12 seconds. The first pass traced two program graphs in
collection and one in learning, with no graph breaks. The next pass used
unseen row counts and compiled no new graphs on either path. Compiled CUDA
BF16 stack expansion preserved legal log-probabilities, critic values, and
gradients within the fixture tolerances. These startup figures and graph
counts describe the fixed inputs, not the full self-play probe, which was
not rerun.

On each GPU, the setup selection passed 4 model and 42 training tests,
including eager-vs-compiled CUDA BF16 program outputs and gradients and
collection-to-learner agreement before and after fused Adam. Both receipts
recorded zero nonfinite and rejected steps. SwiGLU was covered for parity
and the CUDA multiplicity check, but not timing. These timings do not establish
performance for larger batches, packed rentals, or playing strength.

<details>
<summary>Run receipts</summary>

Both 14-reading receipts use seed `61002` and source `2d4fecc1408e`. The
launcher reported approximately $2.47 for Blackwell and $0.74 for L40S.

| GPU | Sealed run | SHA-256 of `program_compile.json` |
| --- | --- | --- |
| Blackwell | [`program-compile@61002`](https://server.etude.gg/runs/104f6e6f139b496297d197a7e8fab920) | `ed95b0a50dab9d349a747ef3ba07d153c612f223b081661eed6468e18c8b89a3` |
| L40S | [`program-compile-l40s@61002`](https://server.etude.gg/runs/fe5f874ab1204f26bdea9cc3299a8943) | `b50e514268533778f554a480273bd50312e2b077fbecc426226f5f2b1403e341` |

The Blackwell follow-up [`replay-blackwell@61003`](https://server.etude.gg/runs/0e89636783684a54b48b92bfbef4a0a5)
passed both CUDA tests on source `3aa330e2caac` and settled at approximately
$0.53. The worker fetched and verified the pinned Git commit after Etude
timed out accepting the source archive. The SHA-256 of `scene_compile_checks.txt`
is `3da00dbbdfd5631fa54bd3d4877c1584aea0e47a76302f9cef7f0872787a0ade`.

</details>
