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
across both machines.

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
zero and the predicted five-point gain, so Quick and Thorough retain beta 1.

Colab refused L4 and G4 allocations. A first RunPod L4 attempt was cancelled
before play because the per-experiment storage prefix could not serve the
checkpoint. The successful retry used the shared `jobs` prefix, which
contains the pinned checkpoint. Etude recorded **about USD 0.32 total**,
including both startups and cleanup, under the USD 5 experiment limit.
Both rentals were deleted.

Earlier aligned checkpoint candidates failed local admission. MTG-681
tracks that work.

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
