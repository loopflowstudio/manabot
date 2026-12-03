# Ataraxos search budget sweep

Does a completed local search improve TLA play enough to justify a larger
GPU budget, and can Academy deliver a 16-world answer on the M4 Max in under
one second? On held-out open-deck TLA deals, I predict the larger finalist will
score at least 55% against its own unsearched checkpoint across four crossed
legs per deal. A score below 55% misses the prediction. A deal-level 95%
interval whose upper bound is below 55% rules out the predicted gain on this
sample. A laptop probe p95 of at least one second misses the latency target.
The total rental cap is USD 5, inclusive of startup and cleanup.

## Laptop result

Keep the **16-world probe, depth 12, and 0.01 prior floor** for the hosted
Academy checkpoint. A 128-world refinement finished within 1.74 s on the four
decisions that needed rollouts. The 16-world stage finished within 0.26 s on
those same decisions, and the other eight positions committed their sole
retained offer immediately. These measurements support serving this checkpoint
locally on the M4 Max. The sweep gives no latency estimate for wider
checkpoints or other laptops.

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

## Offline prefix sweep

One 512-world, depth-40 rollout per position recorded each legal offer's
signed value at every depth. This used 714,484 simulated Commands in 169.4 s
of rollout time and 2.0 s of world materialization, with 6.29 GiB peak process
RSS. Sampling keys each branch by world and original offer, so prefix scoring
can vary worlds, depth, and floor without drawing again. A CPU test checks
that a smaller pruned search exactly matches its cells in the full recording.
Separate MLX forwards can differ in low-order digits, so the offline table
uses a common forward record.

The grid evaluated 1,008 combinations of worlds (8–512), depth (6–40),
prior floor (0–0.03), alpha (0–0.10), and beta (0.25–1.0). Each row uses the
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
concentrated. The prefix scores support retaining the laptop defaults and
testing 64×12 as the larger GPU finalist. Playing strength and a GPU preset
remain pending.

## CUDA throughput and paired strength

Etude validated 24 matches across 12 held-out TLA deals. The 16×12 and 64×12
finalists each play the same unsearched checkpoint in all four deck/seat
assignments, with open decklists and replay verification. A deal enters the
score only after all four legs pass. Etude's intervals resample whole deals.
The arena uses its compatible physical prior and eight concurrent slots.

Both planned aligned checkpoints failed local admission on the sweep's
engine before rental:

| Checkpoint | Admission failure |
| --- | --- |
| `tla_aligned_bf16/screen-ep2@40901`, u400, 5×32 | Unexplained record-token key `5219941014` |
| `l4_ceiling_s2/w384l8@40902`, u800, 6×64 | Ambiguous learned-token row `1480` for runtime row `563` |

The Etude launcher responded and quoted a Colab L4 under the USD 5 job cap,
with price determined on assignment. No run was launched and USD 0 was
spent. CUDA throughput and the strength prediction are unmeasured. An
aligned checkpoint must pass the current engine's admission before the
rental can start. Keep the same paired deals and cap when replacing the pin
in [the sweep declaration](../search_sweep.py).

## Reproduce the laptop measurements

With the hosted update-1000 safetensors at `$checkpoint`, run from the
repository root:

```bash
MANABOT_EVAL_DEVICE=mlx uv run --extra mlx python -m experiments.search_sweep demo \
  --checkpoint "$checkpoint" --seeds 42 43 44 45 --turns 3 6 9 --repeats 3
MANABOT_EVAL_DEVICE=mlx uv run --extra mlx python -m experiments.search_sweep throughput \
  --checkpoint "$checkpoint" --turns 3 6 9
MANABOT_EVAL_DEVICE=mlx uv run --extra mlx python -m experiments.search_sweep record \
  --checkpoint "$checkpoint" --out /tmp/search-prefixes.npz
uv run python -m experiments.search_sweep score /tmp/search-prefixes.npz
```

The recorded matrix and both timing series are available through the
experiment data manifest. Fetch them with:

```bash
doppler run -p manabot -c prd -- uv run python -m manabot.data fetch experiments/data/search_sweep
uv run python -m experiments.search_sweep score experiments/data/search_sweep/laptop-prefixes.npz
```
