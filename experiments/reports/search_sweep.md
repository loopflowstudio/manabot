# Ataraxos search budget sweep

At the same 16 worlds and depth 12, does loosening beta from 1 to 0.02 improve
the hosted width-64 policy on open-deck TLA? I predict beta 0.02 will score at
least 55% against the raw checkpoint and at least five percentage points
above beta 1 on the same 12 held-out deals. Either observed score below its
threshold misses the prediction. A deal-level 95% interval whose upper bound
falls below the corresponding threshold rules out that predicted gain on
this sample. Alpha stays 0.02 and the prior floor stays 0.01. The total
rental cap is USD 5, including startup and cleanup.

## Laptop result

Use **Quick** (16 worlds × searched legal offers) or **Thorough** (128 worlds
× searched legal offers), both at depth 12, alpha 0.02, beta 1, and a 0.01
prior floor. Four searched offers give 64 or 512 total root rollouts. In the
locked Play environment, the probe took at most 0.264 s and the refinement
at most 1.792 s on the four decisions that needed rollouts. The other eight positions committed
their sole retained offer immediately. These measurements support serving
this checkpoint locally on the M4 Max. The sweep gives no latency estimate
for wider checkpoints or other laptops.

Measured at `6691508d5` on M4 Max with MLX 0.32.4 float32 and eight native
threads. The checkpoint is the hosted TLA Trophies policy at update 1000
(`e99899b91d7a…`, width 64). Four authored UR Lessons vs GW Allies deals
(seeds 42–45) played by the native heuristic supplied the first decision
with two to eight legal offers on turns 3, 6, and 9. Timings cover the
staged Academy search after checkpoint load, with three measurements per
position. Each run checked that search preserved the live game digest.

| Completed stage | Samples | Median | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Confidence skip | 24 | 2.8 ms | 3.4 ms | 3.8 ms |
| 16 worlds × 12 | 12 | 0.100 s | 0.247 s | 0.250 s |
| 128 worlds × 12, including probe | 12 | 0.512 s | 1.738 s | 1.738 s |

Peak process RSS was 1.12 GiB for the staged latency run. The p95 is a
descriptive quantile of repeated timings on four searched positions.

On December 3, the same positions and settings were rerun using the locked
`play-runtime` group with automatic device selection. It loaded MLX 0.32.4
float32 and peaked at 1.18 GiB RSS.

| Completed stage in Play runtime | Samples | Median | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Confidence skip | 24 | 2.9 ms | 3.7 ms | 3.7 ms |
| 16 worlds × 12 | 12 | 0.098 s | 0.260 s | 0.264 s |
| 128 worlds × 12, including probe | 12 | 0.506 s | 1.777 s | 1.792 s |

Full-support throughput used seed 42 on the same three turns at depth 12.
The rate counts simulated Commands, including final Commands on terminal
branches. The timed rollout includes native snapshot loading, stepping, and
inference. World materialization is measured separately.

| Worlds | Median rollout | Median Commands/s | Range across positions | Mean world materialization |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.142 s | 4,645 | 4,326–5,337 | 4.5 ms |
| 64 | 0.409 s | 6,230 | 5,581–8,099 | 18.3 ms |
| 128 | 0.862 s | 6,595 | 5,296–7,784 | 35.7 ms |
| 512 | 3.086 s | 6,723 | 5,948–8,288 | 138.5 ms |

## Ataraxos-budget latency

The Stratego paper reports about **1.26 s per move** on one NVIDIA H100 for
1,000 total rollouts at depth 40. It samples roughly 1,000 divided by the
number of legal moves from a learned belief network and tries every legal
move. Its update uses alpha 0.002 and beta 0.02. [Extended Data Fig. 2d and Supplement S3.7](https://arxiv.org/html/2511.07312v2)

Manabot uses open decklists and draws uniformly over physical deals
consistent with public information and known deck counts. Card copies
determine the weights of distinct hidden hands. The benchmark tries every
native legal offer in each world, rounding the world count up to the next
integer. It uses the paper's depth and coefficients and Manabot's uniform
action reference. The clock covers the root read, physical draws, rollouts,
regularized update, and sampled offer. The recorder runs the whole budget
without the interactive deadline. Checkpoint loading and position generation
are outside the clock.

The 40-GPU-core M4 Max ran the hosted width-64 checkpoint in MLX 0.32.4
float32 at `e08d5f441`. The RunPod NVIDIA L4 used the same checkpoint in
PyTorch 2.15.0 float32 with CUDA 13.2 at `6228e6122`. Each used eight native
threads, with one warmup and three timed repeats for each of the three
seed-42 positions.

| TLA turn | Native legal offers | Worlds | Total root rollouts | Simulated Commands | M4 Max median (range) | L4 median (range) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 4 | 250 | 1,000 | 40,000 | 20.00 s (19.62–21.38) | 16.26 s (16.23–16.26) |
| 6 | 2 | 500 | 1,000 | 40,000 | 28.19 s (22.33–37.00) | 16.81 s (16.72–16.98) |
| 9 | 3 | 334 | 1,002 | 40,080 | 18.66 s (13.31–18.67) | 17.27 s (17.08–17.52) |

Across nine timings per machine, the M4 Max averaged **22.13 s** and the L4
**16.79 s**, about 17.6 and 13.3 times the paper's 1.26 s, respectively.
The laptop was shared and heavily loaded. These wall times compare a common
nominal budget across different games, policies, belief models, and hardware.
Forward and readback accounted for 80–83% of L4 rollout time, by position
median. Peak process RSS was 2.90 GiB on M4 Max and 3.12 GiB on L4. The
viewer-state hashes, simulated Command counts, and sampled offers matched
across both machines. The initial L4 timing predates the CUDA compaction
comparison below.

## CUDA forward breakdown and compaction

Enabling `bucketed_shapes=True` and `live_tokens=True` on CUDA
`BaselineSession` cuts width-64 forward wall time at 1,000 × 40 on an NVIDIA L4 by
**13.2–14.4×** (`13.8–14.0 s` down to **`0.96–1.06 s`**) and full decision wall
time by **5.1–6.1×** (`20.9–24.9 s` down to **`3.77–4.18 s`** across 5
alternating pairs per position, no overlap between padded and compact times), while matching
**120,080 of 120,080 simulated Commands** bit-for-bit across all three positions.
GPU compute per decision drops from **`11.0 s`** to **`0.56–0.61 s`**.
The compact width-384 champion in bf16 completes the same full budget in
**6.99–8.48 s** across the three position medians in the final Flame run.
At a shared 256-row forward cap, compaction makes the champion **10.3–10.8×**
faster. All three sampled root offers agree, and 476 of 120,080 simulated
Command indices differ.

### Why padded CUDA forward took 13.9 s

Both baseline (`search_sweep/ataraxos-w64@42` at `127b6bbf6`, `rp-l4-s2-884dfb7d8f6d`)
and compact (`search_sweep/ataraxos-w64-compact@42` at `541a5bb89`,
`rp-l4-s2-e08a8696787c`) runs logged one row per searched decision under nested
`time/search/...` timers (`manabot.infra.profiler.Profiler`) so
`etude.report.Flame` draws the rollout hierarchy directly.

Forward call count was not the cause: each decision made **40 calls** (one per
ply) of 1,000 or 1,002 rows, never hitting the 1,024-row cap. Readback
(`8.8 ms/decision`, 0.06% of forward) and host legal masking (`5.1 ms/decision`,
0.04%) were negligible, and Python launch overhead (`forward/model`,
`0.38 s/decision`) had no implicit CUDA syncs.

The dominant cost was **unbucketed dense padding on CUDA**. `load_torch_policy`
loaded `ActorCritic` with `bucketed_shapes=False, live_tokens=False`, so every
1,000-row ply ran at the observation space's static limits: **482 object slots**
when turn 3 had **14 live objects** (97.1% zero padding), **512 fact slots**
when 0 were live (100% padding), and **256 relation slots** when 0 were live.
Each ply prepared and transferred **493.3 MB** across four slabs (**19.95 GB per
decision**), and `torch.profiler` showed `aten::_native_multi_head_attention`
alone spending **151.6 ms/call** (56% of GPU kernel time: `aten::bmm` 70.8 ms +
`aten::_masked_softmax` 65.6 ms + `_transform_bias_rescale_qkv` 6.5 ms) over
482×482 padded attention matrices, with the rest of the 270.9 ms GPU compute in
dense projections, `add`, `native_layer_norm`, `clamp_min`, `cat`, and
`masked_fill_` over zero-padded slots. The transfer probe measured **67.8 ms/call** with pinned host staging
for 493 MB and **37.0 ms/call** unpinned.

### Etude Flame panel (9 decisions per job, NVIDIA L4, PyTorch 2.15.0+cu132, fp32)

Each Flame covers nine warmed decisions across the three seed-42 positions.
Etude recorded host `1359d64bad82` for the padded job and `c70362e4c503` for
the compact job. Each share uses its own job's decision wall time. The
same-process pairs in the next comparison measure the software speedup.

| Flame node (`time/...`) | Padded baseline (9d / per decision) | Share | Compact fix (9d / per decision) | Share |
| --- | ---: | ---: | ---: | ---: |
| `search` (total active wall) | 186.44 s (20.72 s) | 100.0% | 35.36 s (3.93 s) | 100.0% |
| `search/rollout` | 185.34 s (20.59 s) | 99.4% | 34.33 s (3.81 s) | 97.1% |
| `search/rollout/forward` | 125.27 s (13.92 s) | 67.2% | 8.93 s (0.99 s) | 25.2% |
| `.../forward/sync` | 100.33 s (11.15 s) | 53.8% | 0.37 s (0.041 s) | 1.1% |
| `.../forward/transfer` | 20.93 s (2.33 s) | 11.2% | 3.04 s (0.337 s) | 8.6% |
| `.../forward/model` | 3.43 s (0.38 s) | 1.8% | 5.05 s (0.561 s) | 14.3% |
| `.../forward/readback` | 0.08 s (0.009 s) | 0.04% | 0.04 s (0.004 s) | 0.11% |
| `.../forward/mask` | 0.05 s (0.005 s) | 0.02% | 0.04 s (0.004 s) | 0.10% |
| `.../forward/unattributed` | 0.45 s (0.050 s) | 0.24% | 0.39 s (0.044 s) | 1.11% |
| `search/rollout/prepare` | 37.79 s (4.20 s) | 20.3% | 7.67 s (0.85 s) | 21.7% |
| `search/rollout/step` | 10.23 s (1.14 s) | 5.5% | 6.04 s (0.67 s) | 17.1% |
| `search/rollout/sample` | 8.73 s (0.97 s) | 4.7% | 8.60 s (0.96 s) | 24.3% |
| `search/rollout/encode` | 1.66 s (0.18 s) | 0.9% | 1.60 s (0.18 s) | 4.5% |
| `search/rollout/load` | 0.55 s (0.061 s) | 0.3% | 0.55 s (0.061 s) | 1.6% |
| `search/rollout/gather` | 0.05 s (0.006 s) | 0.03% | 0.06 s (0.006 s) | 0.16% |
| `search/rollout/unattributed` | 1.05 s (0.116 s) | 0.56% | 0.89 s (0.099 s) | 2.53% |
| `search/worlds` | 0.93 s (0.104 s) | 0.50% | 0.86 s (0.095 s) | 2.42% |
| `search/root` + `update` + `unattributed` | 0.16 s (0.018 s) | 0.09% | 0.18 s (0.020 s) | 0.51% |

### Bare-forward floor and layout ablations (turn 3, ply 0, 1,000 rows, L4 fp32)

Timed on one captured 1,000-row `ObservationBatch` (5 warmups, 20 repeats,
median wall time; receipt in `.runs/search-profile/l4-baseline/cuda-profile-receipt.json`):

| Variant | Object / fact slots | H2D MB | Prepare | H2D only | GPU only | Full forward | Speedup | Max legal logit diff | Max value diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`padded`) | 482 / 512 | 493.3 | 42.9 ms | 67.8 ms | 270.9 ms | 333.1 ms | 1.0× | 0 | 0 |
| `bare_h2d_unpinned` (padded) | 482 / 512 | 493.3 | 42.9 ms | 37.0 ms | 270.9 ms | 307.0 ms | 1.1× | 0 | 0 |
| `live_tokens=True` only | 482 / 512 | 493.4 | 118.3 ms | 62.5 ms | 76.5 ms | 139.0 ms | 2.4× | 5.7×10⁻⁶ | 1.4×10⁻⁷ |
| `used_columns` (attn + facts) | 482 / 0 | 444.2 | 76.4 ms | 62.4 ms | 56.9 ms | 118.4 ms | 2.8× | 5.7×10⁻⁶ | 1.4×10⁻⁷ |
| `bucketed_shapes=True` only | 58 / 8 | 41.5 | 21.3 ms | 5.7 ms | 14.7 ms | 20.3 ms | 16.4× | 2.9×10⁻⁶ | 1.3×10⁻⁷ |
| **`bucketed_shapes + live_tokens`** | **58 / 8** | **41.6** | **20.9 ms** | **5.6 ms** | **11.9 ms** | **18.5 ms** | **18.0×** | **5.7×10⁻⁶** | **1.5×10⁻⁷** |
| `tf32` on `bucketed + live_tokens` | 58 / 8 | 41.6 | 22.9 ms | 5.7 ms | 13.0 ms | 18.5 ms | 18.0× | 6.9×10⁻³ | 5.8×10⁻⁴ |

### Matched padded and compact search on L4

Within each checkpoint, both arms use the same seed-42 open-deck positions
on turns 3, 6, and 9, with 1,000–1,002 root rollouts at depth 40. They load the same weights
and use the checkpoint's recommended CUDA precision. Timed pairs per
position alternate arm order in one process after warmup. An untimed run
traces the sampled Command indices at each branch and ply and compares the
sampled root offer. The width-64 run used `rp-l4-s2-e08a8696787c`, with
five timed pairs per position and one forward per ply. The champion run
(`search_sweep/ataraxos-w384l8-paired@42`, `fae9b28fa`) used
`rp-l4-s2-6c9c40d252d1`, with three timed pairs per position and four forwards
per ply in each arm.

| Checkpoint | Turn | Padded decision median (range) | Compact decision median (range) | Paired speedup (range) | Forward median (padded → compact) | Prepare median (padded → compact) | H2D median (padded → compact) | Differing Command indices | Max target / leaf diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Width 64, float32 | 3 | 23.16 s (21.85–24.30) | **3.77 s** (3.63–3.84) | **6.12×** (5.90–6.67×) | 13.79 → 0.956 s | 6.47 → 0.79 s | 19.92 → 2.38 GB | 0 / 40,000 | 1.4×10⁻⁹ / 5.4×10⁻⁷ |
| Width 64, float32 | 6 | 24.93 s (23.91–25.92) | **4.18 s** (4.14–4.31) | **5.99×** (5.55–6.20×) | 13.88 → 1.002 s | 7.63 → 0.98 s | 19.97 → 2.53 GB | 0 / 40,000 | 3.2×10⁻¹¹ / 1.8×10⁻⁶ |
| Width 64, float32 | 9 | 20.87 s (20.18–25.68) | **4.07 s** (4.04–4.12) | **5.08×** (4.99–6.34×) | 13.98 → 1.062 s | 4.14 → 0.93 s | 19.95 → 2.53 GB | 0 / 40,080 | 2.4×10⁻¹¹ / 6.3×10⁻⁷ |
| Champion, bf16 | 3 | 99.02 s (98.78–99.81) | **9.19 s** (9.13–9.26) | **10.84×** (10.67–10.86×) | 89.45 → 6.18 s | 7.14 → 0.88 s | 28.31 → 2.88 GB | 198 / 40,000 | 8.9×10⁻⁴ / 0.553 |
| Champion, bf16 | 6 | 100.94 s (99.30–101.23) | **9.71 s** (9.63–9.88) | **10.32×** (10.25–10.40×) | 89.67 → 6.27 s | 8.61 → 1.08 s | 28.42 → 3.22 GB | 104 / 40,000 | 1.8×10⁻⁷ / 1.058 |
| Champion, bf16 | 9 | 98.90 s (98.35–99.50) | **9.15 s** (9.10–9.17) | **10.81×** (10.73–10.93×) | 88.99 → 6.08 s | 7.10 → 0.89 s | 28.35 → 2.90 GB | 174 / 40,080 | 5.7×10⁻⁸ / 0.639 |

The champion's largest first-ply value difference was 0.00391. Some sampled
branches then diverged, and the largest leaf value difference was 1.058.
The root target moved by at most 0.000892 on any offer. The champion's three
trace digests differ between arms. Agreement on the sampled root offers leaves
equivalence across rollout trajectories and playing strength unproved.

The first champion run (`search_sweep/ataraxos-w384l8@42`, `85ab6dbc1`)
used `tla_fdn_champion/w384l8@65501` raw at update 800. Its nine compact
bf16 timings averaged 7.82 s, including 4.81 s in forward and 2.99 s of that
waiting for CUDA. These runs fit each ply into one forward. Padded bf16 ran
out of CUDA memory on its first warmup at 1,000 rows when fact encoding
requested another 5.86 GiB on the 22.04 GiB L4. The first matched retry
(`search_sweep/ataraxos-w384l8-matched@42`, `97d650234`) capped both arms at
256 rows and reached its 30-minute deadline before delivering the comparison.
The completed retry kept the 256-row cap and used the untimed Command trace
to warm each position. The nine separate compact Flame measurements kept
the full frontier. They averaged 7.93 s per decision, with 4.88 s in forward
and 3.06 s of that waiting for CUDA.

### Where compact search spends time

With CUDA compaction enabled, width-64 GPU compute takes `0.56–0.61 s`
across 40 plies. The compact Flame records `0.041 s` per decision waiting at
`forward/sync`. The remaining
**~3.9–4.2 s/decision** on this 8-vCPU L4 splits nearly evenly across four
host-side phases:
1. `forward` host launch + H2D (`0.99 s`, 25.2% — `model` Python/jagged dispatch
   `0.56 s` + `transfer` `0.34 s` for 2.4–2.5 GB),
2. `sample` (`0.96 s`, 24.3% — Python per-row `policy_probabilities` + `rng.choice`
   over 40,000 rows),
3. `prepare` (`0.85 s`, 21.7% — Rust host preparation across 40 plies),
4. `step` + `encode` (`0.85 s`, 21.6% — native Rust rules stepping and encoding).

The wider champion still spends most of the compact decision in forward.
CUDA model events across the 256-row comparison account for 5.28–5.39 s
per decision with compaction and 84.69–85.31 s with padding, by position median.
MTG-693 covers shared inference in the paired arena.

### High-budget GPU preset

For offline search on an L4, use `SearchConfig(rollouts=1000, depth=40,
alpha=0.002, beta=0.02, prior_floor=0)` with CUDA compaction. The target
rounds up to whole worlds after restricting the prior, giving each searched
offer the same number of rollouts. At this budget the width-64 checkpoint
took 3.77–4.18 s and the bf16 champion took 6.99–8.48 s across the three
position medians, about 3.0–3.3× and 5.5–6.7× the paper's 1.26 s,
respectively. `LocalSearchConfig` accepts the same budget and coefficients
with `sampling="physical_deal"`. The pooled arena uses padded evaluation on
CUDA and retains the checkpoint's action overflow setting. The paired
strength results below use 16 worlds at depth 12. Arena latency and
strength at the 1,000-rollout budget remain unmeasured.
Academy's Quick and Thorough budgets on the hosted checkpoint fit locally on
the M4 Max. Serving the depth-40 preset would have a different latency target.

Etude recorded about USD 0.05 for the champion's memory-limited attempt,
USD 0.35 for the timed-out attempt, and USD 0.29 for the completed run.
The `search_sweep` ledger showed about USD 0.91 committed under the USD 3
cap, including the width-64 runs. All five L4 rentals were confirmed deleted.
The decision rows and both matched comparisons are listed in the
[experiment data manifest](../data.manifest.json). Render the per-run
Flame panels with the following command.

```bash
doppler run -p manabot -c prd -- uv run --extra artifacts --extra evaluation \
  etude report experiments/search_sweep.py \
  --source r2://manabot/jobs/search_sweep
```

## Rollout phase profile

At `317efd796`, the M4 Max ran the hosted width-64 checkpoint in MLX
float32 with eight native threads and at most 1,024 rows per forward. Seed
42 supplied one open-deck position on each of turns 3, 6 and 9 with four,
two and three legal offers respectively. Search tried every offer in each
world at depth 12. Each position had a warmup and three timed repeats per
budget, with rotated budget order. Hidden worlds were uniform physical deals
consistent with the public state and known decklists, weighted by card copies.

| Worlds | Total root rollouts | Median wall time (range), ms | Native step and load | Encoding | Host preparation and checks | Forward and readback | Other rollout work |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 32–64 | 68 (58–84) | 6.5 | 1.2 | 7.7 | 48.9 | 5.0 |
| 128 | 256–512 | 329 (218–425) | 26.7 | 8.9 | 46.1 | 211.7 | 34.5 |
| 512 | 1,024–2,048 | 1,253 (827–1,624) | 63.2 | 33.7 | 173.6 | 820.4 | 155.0 |

Each phase has its own median. Encoding estimates parallel wall time from
writer timings. Native step and load include observation construction and
packing outside that estimate. Forward includes graph construction,
synchronization, readback and masking. Its median share of rollout time across
samples was 66–70%, depending on budget. The rollout clock excludes the root
policy read and world materialization.
Materializing the worlds took a median of 1.9, 13.8 and 54.0 ms at the three
budgets. Peak process RSS was 3.11 GiB. Caching model projections produced
inconsistent forward timings across positions. A zero-copy feature conversion
failed on a prepared fact mask before timing.

Grouping frontier rows by legal-offer count made the softmax bit-identical on
captured logits and cut normalization time at all three budgets. The full
rollout comparison interleaved the candidate with `de8406fe8` on the same
release extension. For each budget it timed nine pairs across the same three
positions, then compared the sampled Command traces at each position and
budget. All nine traces matched, forward shapes and simulated Command counts
matched in every timing pair, and the largest leaf-value difference was
4.8×10⁻⁷.

| Worlds | Median baseline | Median candidate | Median paired time saved (range) |
| ---: | ---: | ---: | ---: |
| 16 | 259 ms | 256 ms | 9.5% (−111.1% to 21.8%) |
| 128 | 767 ms | 762 ms | 0.5% (−32.7% to 25.6%) |
| 512 | 2,903 ms | 2,287 ms | 11.5% (−19.5% to 31.9%) |

The candidate was faster in five of nine pairs at each budget. One-minute
host load climbed from 22.75 to 30.91. The 128-world median fell short of the
required 3% gain, so the engine retains the existing softmax.

## Offline prefix sweep

One 512-world, depth-40 rollout per position recorded each legal offer's
signed value at every depth. This used 714,484 simulated Commands in 169.4 s
of rollout time and 2.0 s of world materialization, with 6.29 GiB peak process
RSS. Sampling keys each branch by world and original offer, so prefix scoring
can vary worlds, depth, and floor without drawing again. A CPU test checks
that a smaller pruned search exactly matches its cells in the full recording.
Separate MLX forwards can differ in low-order digits, so the offline table
uses a common forward record.

The expanded grid evaluated 2,240 combinations of worlds (8–512), depth
(6–40), prior floor (0–0.03), alpha (0, 0.002, 0.02, 0.10), and beta
(0.01, 0.02, 0.25, 0.5, 1.0) from the same recording. Each row uses the
full 512×40 update at the same alpha and beta as its reference. Mode agreement
compares the top offer under each target. Total variation measures how much
probability mass changes. Paired SE uses per-world value differences for the
two offers with highest target probability and averages over searched
positions. A higher budget can reduce standard error while moving the
estimate farther from the deep reference.

| Worlds × depth | Floor | Mode agreement | Mean total variation | Mean paired SE | Skipped positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 × 12 | 0.01 | 12/12 | 0.0048 | 0.0705 | 8 |
| 16 × 6 | 0.01 | 12/12 | 0.0032 | 0.0710 | 8 |
| 16 × 12 | 0 | 12/12 | 0.0008 | 0.0520 | 0 |
| 16 × 12 | 0.003 | 12/12 | 0.0013 | 0.0545 | 6 |
| 16 × 12 | 0.01 | 12/12 | 0.0025 | 0.0588 | 8 |
| 16 × 12 | 0.03 | 12/12 | 0.0035 | 0.0588 | 8 |
| 32 × 12 | 0.01 | 12/12 | 0.0040 | 0.0473 | 8 |
| 64 × 12 | 0.01 | 12/12 | 0.0045 | 0.0353 | 8 |
| 128 × 12 | 0.01 | 12/12 | 0.0044 | 0.0250 | 8 |
| 128 × 20 | 0.01 | 12/12 | 0.0071 | 0.0260 | 8 |

The table holds alpha at 0.02 and beta at 1.0. A 0.03 floor saved no additional
search calls on these deals and removed more probability mass. Eight worlds
raised paired uncertainty over 16. Refining to 64 or 128 worlds reduced
uncertainty on the four searched roots, with no modal change across these
representative rows. This corpus is small and its trained policy is
concentrated.

At depth 12 and a 0.01 floor, the old Academy beta of 0.01 produced two
different top offers from the deep reference at both 16 and 128 worlds. At
beta 0.02, 16 worlds disagreed once and 128 agreed on all 12. The table shows
agreement with the full-support 512×40 target and mean total variation in
parentheses.

| Alpha | Beta | 16 worlds | 128 worlds |
| ---: | ---: | ---: | ---: |
| 0.002 | 0.01 | 10/12 (0.0985) | 10/12 (0.0795) |
| 0.002 | 0.02 | 11/12 (0.0472) | 12/12 (0.0463) |
| 0.002 | 1.00 | 12/12 (0.0024) | 12/12 (0.0043) |
| 0.020 | 0.01 | 10/12 (0.0746) | 10/12 (0.0826) |
| 0.020 | 0.02 | 11/12 (0.0438) | 12/12 (0.0587) |
| 0.020 | 1.00 | 12/12 (0.0025) | 12/12 (0.0044) |

## Paired strength

The beta 0.02 and 1 arms each play the same raw width-64 policy at Quick's
16-world, depth-12 budget. Both use CUDA float32, alpha 0.02 and a 0.01 prior
floor. Etude schedules 24 matches over 12 held-out open-deck TLA deals. Each
match crosses the deck and seat assignments in four replay-verified games.
A deal enters the score only after all four legs pass. The arena pools
eight concurrent slots and uses Academy's physical sampler.

On December 3, Etude run `search_sweep/evals-7f32b71805e9-2` at
`6228e6122` completed all 24 matches, 96 replay-verified games. The
prediction was committed at `fa457824b` before play. The intervals use
Etude's 95% bootstrap with one block per held-out deal and both arms in the
same resample.

| Search arm | Wins–draws–losses vs raw policy | Score | 95% deal interval |
| --- | ---: | ---: | ---: |
| Beta 0.02 | 34–0–14 | 70.8% | 60.4–81.3% |
| Beta 1 | 30–0–18 | 62.5% | 47.9–77.1% |
| Paired difference (0.02 minus 1) | | +8.3 percentage points | −6.3 to +25.0 pp |

The observed scores met both prediction thresholds. Beta 0.02's interval
lies above 55% against the raw policy. The paired difference interval spans
zero and the predicted five-point gain, so Quick and Thorough retain beta 1. These games compare each arm with the
same raw checkpoint and precede the arena's adoption of the shared evaluator
that clips signed outcomes to [−1, 1]. Direct matches between arms, matches
against a common heuristic, equal-wall-time play and champion strength remain
unmeasured.

Colab refused L4 and G4 allocations. A first RunPod L4 attempt was cancelled
before play because the per-experiment storage prefix could not serve the
checkpoint. The successful retry used the shared `jobs` prefix, which
contains the pinned checkpoint. Etude recorded **about USD 0.32 total**,
including both startups and cleanup, under the USD 5 experiment limit.
Both rentals were deleted.

These aligned checkpoint candidates failed local admission during the
playing-strength sweep. The CUDA comparison above uses the update-800 TLA
champion, which admits after MTG-681.

| Checkpoint | Admission failure |
| --- | --- |
| `tla_aligned_bf16/screen-ep2@40901`, u400, 5×32 | Unexplained record-token key `5219941014` |
| `l4_ceiling_s2/w384l8@40902`, u800, 6×64 | Ambiguous learned-token row `1480` for runtime row `563` |

## Reproduce the laptop measurements

With the hosted update-1000 safetensors at `$checkpoint`, run from the
repository root:

```bash
uv run --python 3.13 --locked --no-default-groups --group play-runtime \
  python -m experiments.search_sweep demo \
  --checkpoint "$checkpoint" --seeds 42 43 44 45 --turns 3 6 9 --repeats 3
MANABOT_EVAL_DEVICE=mlx uv run --extra mlx python -m experiments.search_sweep ataraxos \
  --checkpoint "$checkpoint"
MANABOT_EVAL_DEVICE=mlx uv run --extra mlx python -m experiments.search_sweep throughput \
  --checkpoint "$checkpoint" --seeds 42 --turns 3 6 9 --depth 12 --threads 8 \
  --worlds 16 128 512 512 128 16 128 16 512
MANABOT_EVAL_DEVICE=mlx uv run --extra mlx python -m experiments.search_sweep record \
  --checkpoint "$checkpoint" --out /tmp/search-prefixes.npz
uv run python -m experiments.search_sweep score /tmp/search-prefixes.npz
```

Fetch the recorded matrix and timings, including `ataraxos-m4-max.jsonl`
and the verified `ataraxos-cuda-l4.json`, through the experiment data manifest.

```bash
doppler run -p manabot -c prd -- uv run python -m manabot.data fetch experiments/data/search_sweep
uv run python -m experiments.search_sweep score experiments/data/search_sweep/laptop-prefixes.npz
```
