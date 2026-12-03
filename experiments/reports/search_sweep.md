# Ataraxos search budget sweep

Does a completed local search improve TLA play enough to justify a larger
GPU budget, and can Academy deliver a 16-world answer on the M4 Max in under
one second? On held-out open-deck TLA deals, I predict the larger finalist will
score at least 55% against its own unsearched checkpoint across four crossed
legs per deal. A score below 55% misses the prediction. A deal-level 95%
interval whose upper bound is below 55% rules out the predicted gain on this
sample. A laptop probe p95 of at least one second misses the latency target.
The total rental cap is USD 5, inclusive of startup and cleanup. Paired
strength and CUDA throughput remain unmeasured. The hosted width-64 policy
has passed admission and is the checkpoint for the next comparison.

## Laptop result

Use **Quick (16×12)** or **Thorough (128×12)** with alpha 0.02, beta 1 and a
0.01 prior floor for the hosted Academy checkpoint. In the locked Play
environment, the probe took at most 0.264 s and the refinement at most 1.792 s on
the four decisions that needed rollouts. The other eight positions committed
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

Quick and Thorough both use alpha 0.02 and beta 1, which also keeps the
regularization fixed for the planned 16×12 vs. 64×12 paired evaluation.

## CUDA throughput and paired strength

Etude validated 24 matches across 12 held-out TLA deals. The 16×12 and 64×12
finalists each play the same unsearched checkpoint in all four deck/seat
assignments, with open decklists and replay verification. A deal enters the
score only after all four legs pass. Etude's intervals resample whole deals.
The arena uses eight concurrent slots. On December 3, before any scoring, its
world sampler was aligned with Academy's native physical deal.

Both planned aligned checkpoints failed local admission on the sweep's
engine before rental:

| Checkpoint | Admission failure |
| --- | --- |
| `tla_aligned_bf16/screen-ep2@40901`, u400, 5×32 | Unexplained record-token key `5219941014` |
| `l4_ceiling_s2/w384l8@40902`, u800, 6×64 | Ambiguous learned-token row `1480` for runtime row `563` |

The Etude launcher responded and quoted a Colab L4 under the USD 5 job cap,
with price determined on assignment. The attempt ended before launch and cost
USD 0. The hosted width-64 policy can use CUDA float32 once the sweep supports
that precision. The aligned checkpoint admission failures are tracked in
MTG-681. The next run keeps the held-out deals and cap, and compares beta 0.02
with beta 1 in [the sweep declaration](../search_sweep.py).

## Reproduce the laptop measurements

With the hosted update-1000 safetensors at `$checkpoint`, run from the
repository root:

```bash
uv run --python 3.13 --locked --no-default-groups --group play-runtime \
  python -m experiments.search_sweep demo \
  --checkpoint "$checkpoint" --seeds 42 43 44 45 --turns 3 6 9 --repeats 3
MANABOT_EVAL_DEVICE=mlx uv run --extra mlx python -m experiments.search_sweep throughput \
  --checkpoint "$checkpoint" --seeds 42 --turns 3 6 9 --depth 12 --threads 8 \
  --worlds 16 128 512 512 128 16 128 16 512
MANABOT_EVAL_DEVICE=mlx uv run --extra mlx python -m experiments.search_sweep record \
  --checkpoint "$checkpoint" --out /tmp/search-prefixes.npz
uv run python -m experiments.search_sweep score /tmp/search-prefixes.npz
```

The recorded matrix, original timings and `play-runtime-latency.jsonl` are
available through the experiment data manifest. Fetch them with:

```bash
doppler run -p manabot -c prd -- uv run python -m manabot.data fetch experiments/data/search_sweep
uv run python -m experiments.search_sweep score experiments/data/search_sweep/laptop-prefixes.npz
```
