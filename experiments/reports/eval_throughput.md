# Paired evaluation throughput

## Maximum-throughput evaluation recipes

Each vector worker steps its own games, serves its own checkpoint, and
verifies finished deals in the background. Rates count replay-verified games.
Use the commands with a release engine and the [corpus and checkpoints](#reproduce).

| Host | Checkpoint | Device / precision | Workers | Slots / replay threads per worker | Games/hr end to end / play | Peak RSS per worker | Command |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| M4 Max | Trained `w160l8` | MLX / bf16 | 2 | 64 / 2 | 27,584 / 27,950 | 0.94–0.96 GB | `probe m4-w160 --device mlx --precision bf16 --workers 2 --deals 128 --checkpoint "$trained"` |
| M4 Max | Seeded `w384l8` | MLX / bf16 | 2 | 64 / 2 | 25,294 / 26,046 | 1.17–1.19 GB | `probe m4-w384 --device mlx --precision bf16 --workers 2 --deals 128` |
| Mini (M1) | Trained `w160l8` | MLX / bf16 | 2 | 64 / 2 | 4,300 / 4,339 | — | `probe mini-w160 --device mlx --precision bf16 --workers 2 --deals 64 --checkpoint "$trained"` |
| Mini (M1) | Seeded `w384l8` | MLX / bf16 | 2 | 64 / 2 | 3,025 / 3,079 | — | `probe mini-w384 --device mlx --precision bf16 --workers 2 --deals 64` |
| RunPod L4 | Trained `w160l8` | CUDA / float32 | 1 | 64 / 2 | 12,099 after load | — | `probe l4-w160 --device cuda --precision float32 --workers 1 --deals 32 --checkpoint "$trained"` |
| RunPod L4 | Seeded `w384l8` | CUDA / bf16 | 4 | 64 / 2 | 29,945 / 33,662 | 1.89 GB | `probe l4-w384 --device cuda --precision bf16 --workers 4 --deals 128` |

```bash
trained=.runs/eval-throughput/policy/00002000-raw.safetensors
probe() {
  local arm="$1"
  shift
  uv run --no-sync python -m experiments.eval_throughput \
    --output-dir ".runs/eval-throughput/recipes/$arm" \
    --runner vector --slots 64 --replay-workers 2 "$@"
}
```

The M4 Max rows show the fastest arms in the [release panel](#m4-max-release-panel).
The Mini and seeded L4 rates come from independent processes at `cbf310414`,
before `--workers` existed. The Mini's 8-core CPU, 8-core GPU and 16 GiB host
ran 32–64 deals per arm. The brief reports 1.22 GB and 1.82 GB for the trained
and seeded runs, respectively. Per-worker RSS and the exact deal count per
arm are unavailable. The seeded L4 used a 24 GiB GPU and 16 vCPUs. The
trained L4 number comes from the [32-deal precision panel](#runpod-l4-vector-64),
which timed play after model load. Multi-worker throughput on that trained
checkpoint is unmeasured.

Replace a row after a replay-verified run on that host and checkpoint beats
the reference with matched deals, precision and timing. Retain both summaries,
including load averages and per-process peak RSS, and record the revision
beside the comparison. Start each arm with a fresh output directory and reuse
the seeded checkpoint bytes across its comparisons.

## Trained TLA checkpoints on RunPod L4 (MTG-693)

Compact's median paired speedup was 1.020× for width 64, with padded ahead
in one pair. The champion gained 2.487×, and four leg winners changed across
the 512 matched games. The padded champion repeats agreed on every Command and
outcome. CUDA evaluation now defaults to the compact layout (bucketed shapes
and live attention tokens); `--layout padded` reproduces the reference.

One L4 ran both profiles on the same checkpoint bytes and 128 held-out
deals per invocation. Each deal used its four crossed deck and seat
assignments. Four vector workers each had 64 slots and two replay threads.
The three timed pairs per model ran in padded/compact, compact/padded and
padded/compact order. Each profile opened fresh workers and loaded its
checkpoint inside the wall timer. Warm runs, the original-source control,
and the synchronized diagnostics were outside the timing sample.

| Checkpoint and precision | Padded games/hour | Compact games/hour | Paired speedup |
| --- | ---: | ---: | ---: |
| Trophies w64l2 u1000, fp32, pair 1 | 49,811 | 50,800 | 1.020× |
| Trophies w64l2 u1000, fp32, pair 2 | 48,866 | 51,786 | 1.060× |
| Trophies w64l2 u1000, fp32, pair 3 | 50,573 | 50,258 | 0.994× |
| Champion w384l8 u800, bf16, pair 1 | 14,005 | 34,676 | 2.476× |
| Champion w384l8 u800, bf16, pair 2 | 14,007 | 34,838 | 2.487× |
| Champion w384l8 u800, bf16, pair 3 | 14,123 | 36,018 | 2.550× |

| Median by checkpoint | Padded play games/hour | Compact play games/hour | Padded load (s) | Compact load (s) |
| --- | ---: | ---: | ---: | ---: |
| Trophies w64l2 u1000, fp32 | 58,073 | 59,266 | 3.28 | 3.27 |
| Champion w384l8 u800, bf16 | 14,713 | 39,772 | 4.34 | 4.37 |

Each timed arm replay verified 512 games. Width 64 matched all 46,320
Commands per pair and went 235–0–277 (wins, draws, losses) in both profiles.
Every champion pair had the same 26 first Command mismatches among 49,011
aligned decisions (0.0530%). Those diverged in 26 of 512 games (5.08%) and
changed four winners (0.781%). Two wins became losses and two losses became
wins. Both profiles went 316–0–196. The paired change in score was 0.00
percentage points, with a 95% interval of −0.781 to +0.781 points from
resampling whole deals. The first difference was at deal 40900, leg 1,
decision index 207. On the same pre-decision state, padded chose offer 3 and
compact chose offer 4. The comparison stops counting aligned Commands at
each game's first divergence.

The pinned original and synced padded control matched at width 64. For the
champion they took different Commands in one leg and produced the same
winner in all 512. Both timed profiles ran from the synced revision
`ea4d92452`, with Python 3.13.7 and Torch 2.15.0+cu132. Both revisions used
native extension `f46da00cd93b` and lockfile `987d796224f0`. The timing
worker used an AMD EPYC 7542 with a 13.6-vCPU cgroup quota. The L4 was
`exp73-layout-gpu-c00da33c0d8d`.

The timed summaries, original controls, replay receipts, and width-64
profiled receipts are in Etude run `mtg693/l4-vector-profiles-retry@0`,
output `arena-results.tar.gz` (SHA-256
`45a81d573a2b4a9c26b1d161599b6f3a245739666ca7163facb2b7c0e3ca8f79`).
The post-run comparator initially keyed by transient worker stream,
which can change when games finish in a different order. Rejoining the
retained traces by deal, deck order and seat produced the counts above.

Separate diagnostics measured the device counters below. The clocks are
sums across workers and can overlap. The two profiles for each checkpoint
used the same host for that diagnostic pair. The champion diagnostic pair
ran later on L4 `exp73-layout-gpu-d0b1be8f03dc`, with the same code and
lockfile and a separately built extension (`09628521ec9e`), after the
timing rental was released.

| Diagnostic | Forwards / rows | Rows/call, mean / p50 / p90 | Transfer (GB) | CUDA model (worker s) | Host prepare / forward (worker s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width 64 padded | 1,355 / 46,320 | 34.18 / 31 / 64 | 22.87 | 51.45 | 7.22 / 64.85 |
| Width 64 compact | 1,355 / 46,320 | 34.18 / 31 / 64 | 4.98 | 53.67 | 6.82 / 63.28 |
| Champion padded | 1,627 / 50,279 | 30.90 / 21 / 64 | 34.66 | 385.46 | 11.20 / 400.87 |
| Champion compact | 1,630 / 50,264 | 30.84 / 21 / 64 | 5.73 | 105.62 | 6.63 / 115.84 |

On 74 captured width-64 rows, compact's maximum absolute differences
were 8.58e-6 in legal logits and 9.69e-7 in critic values, both below
1e-4. On 48 champion rows the maxima were 0.125 and 0.00391. The
champion exceeded the 0.001 legal-logit gate and passed the 0.01 critic
gate. Regrouping the same champion rows through the padded profile produced
the same maxima. The host phases are available in the
[width-64 Flame panel](eval_throughput_l4_w64.svg) and
[champion Flame panel](eval_throughput_l4_w384.svg).

Etude run `mtg693/l4-champion-diagnostics@0` holds the champion
`arena-results.tar.gz` (SHA-256
`3dcda3cc0113c8f5391fda1f94ee2bbf46132575349f2298a69c69fd682c611e`).
Etude recorded all three paid rentals deleted. It lists USD 0.0849
billed for setup, USD 0.1197 billed for the timing rental, and an
estimated USD 0.09 for the separate champion diagnostics.

### MLX layouts on M4 Max (MTG-693)

Live-token attention does not make MLX faster, so its layout table entry
keeps trimmed attention columns. The check used real self-play rows captured
by `manabot.backends.torch.capture` from small Gray Ogre and Llanowar Elves
decks: 16 streams, at most 16 rows per collection forward, 64-row learner
minibatches, a 4-head model with one attention layer at widths 64 and 160.
Peak capture RSS was 1.3 GB.

Every layout passed `manabot.backends.parity` in float32 against the padded
CPU Torch reference: the table's one-row and batched entries, and live tokens
with and without bucketed shapes. Legal logits differed by at most 7e-9 and
values by at most 4e-7 over 24 collection calls, with four learner
minibatches and one Adam step. In bfloat16 at width 64, every layout,
including the current entries, failed only the learner-loss gate. Width 64
is below the bf16 floor of 160. At width 160 in bfloat16, every layout passed
the logit and value gates (legal logits within 8.4e-5). The learner loss
differed by 0.0083 unbucketed and 0.031 with bucketed shapes, against a 0.01
gate. Over more minibatches the padded layout misses that gate too; the gap is
bfloat16 critic rounding, not bucketing
([MLX bfloat16 learner loss](#mlx-bfloat16-learner-loss-mtg-693)).

Median host preparation plus MLX forward per call over six interleaved
repeats, in milliseconds:

| Width, precision | Rows | Padded | Table batched entry | Live tokens, bucketed |
|---|---|---:|---:|---:|
| 64, float32 | collection | 8.08 | 3.65 | 3.42 |
| 64, float32 | learner 64 | 6.20 | 2.17 | 2.13 |
| 160, float32 | collection | 9.40 | 3.14 | 3.32 |
| 160, float32 | learner 64 | 9.10 | 2.21 | 2.15 |
| 160, bfloat16 | collection | 8.30 | 3.37 | 3.51 |
| 160, bfloat16 | learner 64 | 7.90 | 2.39 | 2.46 |

Live tokens differ from the batched entry by −6% to +6%, with no consistent
direction. Both compact layouts are 2.2–4.1× faster than padded. These
shapes are much smaller than recipe models (eight attention layers, hundreds of
streams), so the comparison does not rule out a gain at recipe size.

### MLX bfloat16 learner loss (MTG-693)

The bucketed learner-loss miss above is not a bucketing bug. Bfloat16 moves
the critic term on every layout, and the end-to-end gate measured that motion
against a loss whose policy and critic terms nearly cancel. The parity check
now gates loss arithmetic and reports the end-to-end loss in bfloat16.

The comparison used the same captures, 48 learner minibatches of 16 rows each
and the padded float32 CPU Torch reference. Each layout's loss is split into
its policy and critic terms. Differences are relative to the reference's
|policy| + |critic| term magnitudes, so near-zero summed losses do not inflate
them. "Arithmetic" feeds the MLX forward outputs through the float32 Torch
objective and compares the result with MLX's own loss. Peak RSS was 0.8 GB.

| Width | MLX layout | Loss | Critic term | Policy term | Arithmetic | Loss, old gate |
|---|---|---:|---:|---:|---:|---:|
| 64 | float32, every layout | ≤ 3.1e-6 | ≤ 2.1e-6 | 6.9e-6 | ≤ 2.7e-6 | ≤ 1.1e-5 |
| 64 | bfloat16 padded | 0.013 | 0.037 | 2.8e-4 | 3.1e-6 | 0.050 |
| 64 | bfloat16 batched entry | 0.023 | 0.050 | 2.8e-4 | 3.2e-6 | 0.077 |
| 160 | float32, every layout | ≤ 7.7e-6 | ≤ 6.9e-6 | 2.5e-5 | ≤ 6.1e-6 | ≤ 3.2e-5 |
| 160 | bfloat16 padded | 0.043 | 0.217 | 1.1e-4 | 1.8e-5 | 0.154 |
| 160 | bfloat16 batched entry | 0.016 | 0.118 | 1.0e-4 | 1.8e-5 | 0.052 |

The one-row entry matched padded, and bucketed live tokens matched the batched
entry. The critic and policy columns are relative to their own reference terms.
The old gate divided by the summed loss.

- The policy term agrees to 1e-4 in every bfloat16 layout. All of the gap is
  in the critic term, whose bfloat16 outputs differ by at most 0.006, within
  the 0.01 value gate.
- At width 160 the padded layout is further from float32 than the batched
  entry. The earlier four-minibatch result happened to pick minibatches where
  the reverse held.
- Arithmetic stays at 1.8e-5 or less in both dtypes, so MLX computes the
  objective correctly on whatever forward outputs it produces.

The parity check (`manabot/backends/parity.py`) now gates loss arithmetic at
0.1% in both dtypes. A loss that reads padded rows or normalizes over the
wrong count moves it by order one. A test inflates the tested backend's loss
by 1% and the gate fails. Float32 still gates the end-to-end loss at 0.1%;
bfloat16 reports it. Logit and value gates are unchanged.

The full-gradient cosine gate had the same weakness. Over 48 minibatches at
width 160, bfloat16 cosines fall to 0.55 with the one-row entry and 0.21 with
the batched entry. Both minima come from minibatch 44, whose reference
gradient norm (0.022) is 24× below the median (0.53). The error norm there
(0.020–0.026) matches the absolute error elsewhere. Median relative gradient
error is 3.8% one-row and 3.1% batched. At width 64 every bfloat16 layout
reaches 0.957. Scripts and receipts: `.runs/mtg693/mlx-bf16-loss/`.

Bfloat16 now gates each minibatch's full-gradient error norm at 0.15 of
max(its own reference norm, the capture's median reference norm). Float32
keeps the cosine gate, and bfloat16 still reports cosines. On the w160
capture (minibatches 0–44, batched entry) the clean run passes every check:
the worst gradient error is 0.090 (minibatch 12, median reference norm
0.478), and the median is 0.023. Minibatch 44 has cosine 0.547, error norm
0.020 and reference norm 0.022, so it now passes.

Scaling MLX's gradient through the objective's inputs by 0.8 leaves the
forward pass and loss unchanged. With that injection the gate fails on 26 of
45 minibatches (worst 0.221, median 0.187). Logits, values and loss
arithmetic still pass, so only the gradient gate catches it. Scaling the
critic path alone gives the same result, because the critic term dominates
these gradients. Two injections that should have failed did not move the
gradient. Padded logits entering the partition change nothing, because the
forward already writes padded logits 1e8 below the legal maximum. Scaling
only the policy path changes too small a part of the gradient. The margin is
narrow: the clean maximum (0.090) leaves room for a scaling error of about 10%
on the largest minibatches. Each run takes 7–8 minutes on the M4 Max with a
peak RSS of 1.7 GB. Script and receipts: `.runs/mtg693/mlx-grad-gate/`.

## Etude synchronous worker smoke (MTG-527, November 29, 2026)

The managed M4 Max runner replay-verified 512 games at 18,799 games/hour.
The standalone two-worker reference ran immediately afterward at 20,608
games/hour. Both fell below the 31,000 target. They ran from 19:11 to 19:14
Pacific time with 64 game slots and two replay threads per worker.

The managed CLI omitted `--device` with `MANABOT_EVAL_DEVICE=cpu` set in the
parent. Both workers selected MLX bf16 from `ETUDE_EVAL_DEVICE=metal`.
Etude PR #161 at `ae1444ff2883f87dfea17edf13ff2a52a623353e` reported two Metal
workers and one 128-match bucket in run `d230743b7152278a`. Each worker
received one 64-deal wave. The release engine was built from `f3172f095`.
Both arms used MLX 0.32.4 and the trained raw update-2000 `w160l8` checkpoint
(`26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`).

| Arm | Wall (s) | Games/hour end to end / play | Forwards / decision rows | Mean / row-weighted batch | Worker forward seconds, summed | Slowest policy load (s) | Peak RSS per worker (GB) | One-minute load start → end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Etude managed | 98.05 | 18,799 / 20,521 | 972 / 44,352 | 45.63 / 60.25 | 103.53 | 0.69 | 0.92, 0.93 | 9.92 → 14.26 |
| Standalone vector, two workers | 89.44 | 20,608 / 21,340 | 925 / 44,429 | 48.03 / 60.31 | 106.82 | 0.78 | 0.89, 0.85 | 13.60 → 17.39 |

The shared `eval-throughput` arena produced identical match keys, deck
assignments, game seeds and player seeds on all 512 legs. Actions and state
digests matched on 486 legs, terminal records on 487, and winners and scores
on 509. All 26 action differences began at a checkpoint decision with the
same pre-decision state digest and policy RNG seed. The arms made different
forward batches and ran under varying host load. This pair leaves the source
of the policy divergence and the pool's isolated overhead unresolved.

The managed workers spent 90.51 and 90.01 seconds in their assignments.
Batch p50, p90 and maximum were 64 in both arms. Of the managed forwards,
596 used all 64 slots and 190 used eight or fewer. Both workers replayed
through their one-row tails. At more than 128 deals in a shared two-worker bucket,
Etude's 64-deal wave cap would add a drain before each worker can take more
deals. This run exercised one wave per worker. CUDA's pool sizing considers
CPU and host memory. The standalone pool also accounts for GPU free memory,
a routing difference for PR #161. CUDA was outside this measurement.

The two summaries, per-wave reports, replay receipts and leg comparison are
under `.runs/eval-throughput/mtg527/` in the `*-shared-arena` arm directories
and `shared-arena-leg-comparison.json`. The earlier `managed-m4-w160` and
`vector-m4-w160` directories retain the first smoke, which ran at 11,035 and
9,523 games/hour using separate arena identities.

## Manabot-owned evaluation workers (MTG-523)

### M4 Max release panel

The November 29, 2026 panel ran evaluation code at `d8143855c` on a
16-core M4 Max with a 40-core GPU, 128 GiB unified memory, macOS 26.7.4,
Python 3.13.15, Torch 2.15.0 and MLX 0.32.4. The release engine extension's
SHA-256 was `7fdea1712dfbeb245be34841930d79f6261b40c1841796b383620f6992308d39`.
Each sequential arm used the first 128 held-out trophy deals (512 games),
native-v3 heuristic, 64 slots and two replay threads per worker. Across
arms of each width, the trained raw update-2000 checkpoint
(`26ff27b76cff…`) and the seed-1 wide checkpoint (`25b93ce31689…`) each
kept the same bytes.

End-to-end wall time starts at worker-pool entry and ends at teardown. It
includes worker startup, policy loading, vector play, replay and retention.
The CLI prepares the matches before that timer and reads the replay receipts
afterward. The play rate divides 512 games by the slowest worker's batch
duration after subtracting its policy loads. RSS is the minimum and maximum
of the worker high-water marks in decimal GB. The one-worker arm measures
the CLI process and the multi-worker arms measure the children. Each row is
one fresh run. This panel used round-robin deal assignment within a checkpoint
group. The current runner assigns contiguous shards with the same deal counts
for these recipes and includes cold host reads in policy load time.

| Checkpoint | Arm | Workers | Wall (s) | Games/hr end to end | Games/hr play | Policy decisions | Peak RSS per worker (GB) | One-minute load start → end |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trained `w160l8` | MLX bf16, explicit | 1 | 79.87 | 23,078 | 23,119 | 45,038 | 1.19 | 3.01 → 5.97 |
| Trained `w160l8` | MLX bf16, default | 2 | 67.81 | 27,181 | 27,700 | 44,774 | 0.94 | 4.47 → 4.12 |
| Trained `w160l8` | MLX bf16, explicit | 2 | 66.82 | 27,584 | 27,950 | 44,981 | 0.94–0.96 | 4.03 → 4.18 |
| Seeded `w384l8` | MLX bf16, explicit | 1 | 100.71 | 18,302 | 18,335 | 25,598 | 1.50 | 3.37 → 2.75 |
| Seeded `w384l8` | MLX bf16, default | 2 | 72.87 | 25,294 | 26,046 | 25,598 | 1.17–1.19 | 5.28 → 3.74 |
| Seeded `w384l8` | MLX bf16, explicit | 2 | 88.21 | 20,895 | 21,244 | 25,598 | 1.19 | 5.97 → 4.47 |
| Trained `w160l8` | CPU float32, default | 16 | 194.96 | 9,454 | 9,570 | 44,796 | 1.46–1.49 | 4.18 → 62.18 |

With device, precision and worker count omitted, the CLI selected MLX bf16
and two workers. The two-worker arms beat their one-worker references by
18–20% at `w160l8` and 14–38% at `w384l8`, across two runs with two
workers per width on a shared host.

With `--device cpu`, the default started 16 workers with eight deals each,
so each vector peaked at 32 live games.

Every arm passed Command replay for all 512 games. The seeded MLX arms
matched actions, pre-decision digests, endings and winners for all 512 legs.
The trained MLX comparisons varied across runs, including at the same worker
count. Forward batch composition can change when deals backfill as replay
finishes. Each arm's rate counts the games it actually played.

| Trained MLX bf16 comparison | Matching action traces | Matching pre-decision digest sequences | Matching endings | Matching winners |
| --- | ---: | ---: | ---: | ---: |
| Default two workers vs one worker | 491 | 492 | 492 | 511 |
| Explicit two workers vs one worker | 490 | 492 | 492 | 511 |
| Default vs explicit two workers | 489 | 491 | 491 | 510 |

The measuring checkout retains the checkpoint, seven summaries, replay
receipts and `arm-parity.json` under `.runs/eval-throughput/mtg523/`.

### Independent processes at `cbf310414`

The MTG-523 brief recorded this November 29, 2026 sweep. Independent
processes used 64 slots and two replay threads each. All games passed
Command replay. M4 Max and L4 used 128 deals per arm. The Mini used 32–64.
The original per-arm summaries were unavailable in the measuring checkout.

| Host | Checkpoint | Backend and precision | Independent games/hr by worker count | Etude 0.5.0 shared inference games/hr |
| --- | --- | --- | --- | ---: |
| M4 Max | Trained `w160l8` | MLX bf16 | 1: 24,243 · 2: 33,000 · 3: 33,455 · 4: 23,018 | ~21,943 (15 game processes) |
| M4 Max | Seeded `w384l8` | MLX bf16 | 1: 22,443 · 2: 26,119 · 4: 23,803 | 21,032 (15 game processes) |
| Mini (M1) | Trained `w160l8` | MLX bf16 | 1: 3,484 · 2: 4,300 | 3,586 (7 game processes) |
| Mini (M1) | Seeded `w384l8` | MLX bf16 | 1: 2,848 · 2: 3,025 | — |
| RunPod L4 | Seeded `w384l8` | CUDA bf16 | 1: 17,627 · 2: 26,822 · 3: 29,249 · 4: 29,945 | 28,215–29,268 (MTG-514, 12 game processes) |

The brief attributed 13.1 s (15% of wall time) to agent transport for
the M4 Max's seeded managed arm and 34.2 s (13.3%) for the Mini's trained
managed arm. The Mini's trained MLX float32 arms delivered 2,770 and 3,214
games/hour at one and two workers. Its seeded MLX float32 arm delivered
2,376 at one worker. The trained MPS float32 and six-process CPU scalar
rates were 1,932 and 1,452. The M4 Max's 12-process trained CPU scalar run
delivered 6,215 games/hour.

## Native heuristic and background replay (MTG-506)

The first exploratory calibration (MTG-497) ran at `08a854747f` on
2026-11-27 on the M4 Max (16 CPU cores, 40-core GPU, 128 GiB unified memory,
macOS 26.7.4, PyTorch 2.15.0).

At `ad8b9dbaab`, the vector runner settled the built-in heuristic's turns
inside the engine, retained compact decision annotations, and checked each
finished deal on one of two replay threads. Each vector round batched the
checkpoint decisions from all live slots. Slots drain after the final deal
is seated, so the mean includes the smaller batches near the end.

The panel used the same checkpoint bytes and 32 held-out trophy deals as
MTG-497. The `native-v3` heuristic keeps its turn state for each game and its
registration yields a new player-seed cohort. Replay and action parity compare
arms within this panel. The historical rates below show the overall throughput
change across revisions and cohorts.

The Apple and L4 arms used one release build per host and one Torch CPU
thread. The native extensions were `6a2d43d4d292…` on macOS and
`558bb3a393d9…` on Linux. Each table row reports one run. For vector arms,
other arena time is wall time minus synchronized forwards and includes any
wait for replay at the end.
The sum of replay-worker durations can overlap both gameplay and another
worker. Scalar replay runs inline and has its own wall-time column.

### M4 Max

| Checkpoint | Arm | Games/hr | Wall (s) | Forward (s) | Other arena (s) | Replay (s) | Mean / max rows | Largest stage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Trained `w160l8` | CPU scalar | 951 | 484.7 | 363.2 | 96.1 | 25.3 | 1.00 / 1 | Forward |
| Trained `w160l8` | MPS vector-64 | 11,959 | 38.5 | 32.9 | 5.7 | 5.4 | 36.30 / 64 | Forward |
| Trained `w160l8` | MLX vector-64 | 10,328 | 44.6 | 32.7 | 11.9 | 12.7 | 36.30 / 64 | Forward |
| Seeded `w384l8` | CPU scalar | 1,153 | 399.8 | 303.9 | 74.4 | 21.5 | 1.00 / 1 | Forward |
| Seeded `w384l8` | MPS vector-64 | 11,449 | 40.2 | 36.2 | 4.0 | 3.9 | 30.78 / 64 | Forward |
| Seeded `w384l8` | MLX vector-64 | 13,429 | 34.3 | 30.3 | 4.0 | 4.1 | 30.78 / 64 | Forward |

The trained MPS arm met the targets of 4,000 games/hour, 32 mean rows, and
forward as the largest stage. It spent 85% of wall time in forwards and ran
6.0× as many games/hour as the historical MPS-64 arm. The seeded MPS arm
ran 6.1× as many.

### RunPod L4

The CUDA arms ran sequentially on one NVIDIA L4 with an AMD EPYC 9254 host,
driver 595.112.07, and PyTorch 2.15.0+cu132.

| Checkpoint | Arm | Games/hr | Wall (s) | Forward (s) | Other arena (s) | Replay (s) | Mean / max rows | Largest stage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Trained `w160l8` | CUDA vector-64 float32 | 12,029 | 38.3 | 27.7 | 10.6 | 12.8 | 36.30 / 64 | Forward |
| Trained `w160l8` | CUDA vector-64 bf16 | 8,413 | 54.8 | 43.6 | 11.2 | 10.8 | 35.89 / 64 | Forward |
| Seeded `w384l8` | CUDA vector-64 float32 | 11,199 | 41.1 | 33.4 | 7.7 | 7.1 | 30.78 / 64 | Forward |
| Seeded `w384l8` | CUDA vector-64 bf16 | 20,661 | 22.3 | 13.7 | 8.6 | 9.1 | 30.78 / 64 | Forward |

Float32 delivered 3.3× historical CUDA throughput on both checkpoints. In
the new panel, bf16 reduced throughput by 30% on the trained model and
increased it by 85% on the seeded model.

### Replay parity

All 1,280 games passed replay. Against the scalar arms, every float32
vector arm matched all 128 checkpoint action traces, pre-decision digests,
final digests and scores for each checkpoint. The seeded bf16 arm also
matched exactly. The trained bf16 arm matched all 128 scores, 109
action-index traces and 111 game endings.

The rental `mtg497-l4-5983ff37999e` ran under `--max-usd 5`. Etude recorded
an estimated USD 0.11 at cleanup, and RunPod confirmed deletion at 02:21 UTC
on 2026-11-28. The ten summaries, comparisons and replay receipts are under
`.runs/eval-throughput/mtg506/`.

The panel predates `c2db934c5`, which refreshed scalar cutoff diagnostics
at close. The measured records retain the settled game outcome, and the
pipeline fix updates the nested diagnostic context after play.

### Provenance profile

Matched 16-deal MPS profiles at `b69d28df7c` and `ad8b9dbaab` used the same
release extension. Across 80 calls, cumulative time in
`runtime_fingerprints` fell from 1.782 s to 0.027 s, and admission fell from
1.980 s to 0.234 s. The profiles took 24.7 s and 28.6 s overall, including
18.9 s and 21.8 s in forwards. Both replayed all 64 games and agreed on
5,964 checkpoint actions, pre-decision digests and game endings.

## MLX attention compilation (MTG-513)

On 2026-11-28, an M4 Max with MLX 0.32.4 replayed 164 prepared forward
batches per seeded checkpoint (3,706 decisions each, captured from the
vector-64 runner on 16 held-out deals at `0954092a62`). Both arms used the
same fixed weights, encoded catalog, and padded batch. After one compiled
warmup over every batch, two timed repeats alternated eager and compiled
first. Times include evaluation and host readback. One-minute load averages
at the end of repeats ranged from 4.5 to 18.9 across the 16-core host.

| Model | Precision | Eager ms/call | Compiled ms/call | Time saved | Max legal logit delta | Greedy choices changed / 3,706 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Seeded `w160l8` | float32 | 57.01 | 57.87 | -1.5% | 6.05e-9 | 0 |
| Seeded `w160l8` | bf16 | 27.83 | 27.79 | 0.2% | 1.33e-4 | 16 |
| Seeded `w384l8` | float32 | 155.11 | 150.30 | 3.1% | 8.85e-9 | 0 |
| Seeded `w384l8` | bf16 | 95.05 | 96.07 | -1.1% | 9.92e-5 | 21 |

Both bf16 results fell below the planned 10% gain. Float32 timing comparisons
swapped direction between repeats at each width. The full-game panel used
compiled padded attention for float32 and eager attention for bf16. The
2026-11-28 concept review removed compiled attention from the evaluation path
after reproducing stale weights following a parameter update. MTG-516 covers
whole-forward compilation on bucketed inputs.

## Full-game precision defaults (MTG-513)

The panel ran at `e8abd4db9f` on November 29, 2026 UTC. Each arm played
32 held-out TLA trophy deals (128 games) with the native-v3 heuristic.
Vector play used compact records and background replay. The scalar
references used the same checkpoint files, decks and seeds, with inline replay.
The trained `w160l8` was raw update 2000
(`26ff27b76cff…`, 6,492,482 parameters). The seed-1 `w384l8` used the
current layout (`f60746c1d6b7…`, 33,756,674 parameters).

### M4 Max, vector-64

The 16-core M4 Max ran macOS 26.7.4, PyTorch 2.15.0 and MLX 0.32.4.
Three interleaved repeats per arm started with freshly loaded policies.
The one-minute load averages sampled before and after vector runs ranged
from 4.07 to 33.02. Timing starts after model load and includes initial
tracing on the compiled float32 MLX path, plus admission, play, replay and
retention on every arm. Wall and forward seconds are minimum / median /
maximum. Throughput and mean rows per forward are medians.

| Checkpoint | Device | Precision | Wall (s) | Forward (s) | Games/hr | Rows/forward |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Trained `w160l8` | MLX (compiled) | float32 | 32.1 / 34.0 / 65.5 | 25.1 / 25.2 / 53.5 | 13,550 | 36.30 |
| | MLX (eager) | bf16 | 22.5 / 23.3 / 24.7 | 15.2 / 15.5 / 16.1 | 19,819 | 35.92 |
| | MPS | float32 | 38.9 / 40.3 / 42.4 | 32.4 / 33.8 / 34.7 | 11,430 | 36.30 |
| | MPS | bf16 | 40.5 / 41.2 / 107.6 | 34.0 / 34.4 / 92.0 | 11,184 | 36.04 |
| Seeded `w384l8` | MLX (compiled) | float32 | 34.5 / 35.5 / 84.1 | 29.5 / 31.0 / 67.2 | 12,985 | 30.76 |
| | MLX (eager) | bf16 | 24.9 / 25.8 / 29.0 | 20.6 / 20.6 / 21.3 | 17,847 | 30.76 |
| | MPS | float32 | 41.2 / 42.9 / 45.5 | 37.1 / 38.7 / 40.0 | 10,750 | 30.76 |
| | MPS | bf16 | 40.3 / 41.6 / 48.5 | 35.2 / 37.4 / 42.8 | 11,076 | 30.76 |

MLX bf16 increased median throughput by 46% on the trained checkpoint and
37% on the seeded checkpoint. The bf16 wall-time range was below the
float32 range for both checkpoints. On MPS, bf16 changed median throughput
by −2% and +3%, with a slower wide run in the first repeat. At these widths,
the automatic selection uses bf16 on MLX and float32 on MPS.

### RunPod L4, vector-64

The four CUDA arms ran sequentially on an AMD EPYC 9254 host with driver
595.112.07 and PyTorch 2.15.0+cu132. Each arm ran once.

| Checkpoint | Precision | Wall (s) | Forward (s) | Games/hr | Rows/forward |
| --- | --- | ---: | ---: | ---: | ---: |
| Trained `w160l8` | float32 | 38.1 | 27.1 | 12,099 | 36.30 |
| | bf16 | 55.6 | 44.2 | 8,289 | 35.89 |
| Seeded `w384l8` | float32 | 41.1 | 33.9 | 11,220 | 30.76 |
| | bf16 | 22.9 | 14.7 | 20,122 | 30.76 |

Bfloat16 reduced throughput by 31% for 20-wide heads and raised it by 79%
for 48-wide heads. The recommendation uses float32 for the trained model
and bf16 for the seeded model, consistent with the measured CUDA attention
dispatch crossover. [L4 evaluation precision profile](eval_precision_profile.md)

### Vector replay and parity

All 3,840 CLI games passed Command replay, including the two M4 Max scalar
references. Comparisons pair deal seed and leg, then compare checkpoint
actions and their pre-decision digests. Scalar records include the
heuristic's turns, so their comparison uses the entries annotated
`player_id="candidate"`. Every float32 arm matched its scalar reference on
all 128 checkpoint action traces, pre-decision digests, game endings and
scores. Each Apple arm reproduced its comparison counts in all three repeats.

| Checkpoint | bf16 device | Matching action traces | Matching pre-decision digests | Matching endings | Matching scores |
| --- | --- | ---: | ---: | ---: | ---: |
| Trained `w160l8` | MLX | 106 | 107 | 108 | 127 |
| | MPS | 115 | 116 | 117 | 128 |
| | CUDA | 109 | 110 | 111 | 128 |
| Seeded `w384l8` | MLX, MPS and CUDA | 128 each | 128 each | 128 each | 128 each |

The trained float32 reference won 113 games. Each MLX bf16 repeat won
112, losing deal 40926, leg 0, which float32 won. The other trained arms
each won 113. The seeded checkpoint won 11 games in each arm.
The CPU reference deals were partitioned across independent scalar
processes for verification.

### Shared inference through Etude

Etude SDK 0.5.0 ran the real `tla_trophies.play_many` callback with one
shared inference process. It provisioned 15 game processes on the M4 Max
and four on the L4, with one inference thread on each host. Each row is
one 32-deal run in the device's resolved precision. Wall time includes
Etude startup and result delivery.

| Checkpoint | Device | Precision | Wall (s) | Games/hr | Batches | Rows/batch | Etude run |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Trained `w160l8` | MLX | bf16 | 31.4 | 14,680 | 846 | 14.49 | `c8fe32de47defb25` |
| | CUDA | float32 | 40.4 | 11,408 | 911 | 13.69 | `81b1c142dea28168` |
| Seeded `w384l8` | MLX | bf16 | 32.7 | 14,080 | 440 | 15.16 | `0c708d14e0a2eb14` |
| | CUDA | bf16 | 24.4 | 18,872 | 478 | 13.96 | `81a3ff61bb8c92a3` |

The callback used explicit matches in the managed `tla-trophies` seed
cohort. The L4 CPU scalar references used the same pairing spec and ran
independent groups of deals. For each shared arm the compute class in the
retained rows matched the declared precision.

All 768 managed and reference games passed replay. Trained CUDA float32
matched all 128 scalar action traces, pre-decision digests, endings and
scores. Trained MLX bf16 matched 110 action traces, 111 pre-decision
digests, 110 endings and 127 scores. The trained scalar reference won 111
games. MLX bf16 lost deal 40913, leg 3, which the scalar arm won. Both
seeded bf16 arms matched all 128 scalar traces, digests, endings and scores.

Etude rejected a managed attempt with the unversioned heuristic config
before play. The full panel declared `native-v3`.
A separate one-deal run through the versioned `held_out_jobs` declaration
played and replayed all four games in MLX bf16. Fresh declarations bind the
heuristic version in their opponent, environment and tournament name.

The rental `mtg497-l4-3aa6ef1da1e9` used `--max-usd 5`. Etude recorded an
estimated USD 0.39 at cleanup. RunPod confirmed deletion at 02:33 UTC.
The checkpoint files, timing and load logs, replay receipts, comparison
results and drivers are under `.runs/eval-throughput/mtg513/`.

## Workload

- The first 32 held-out TLA trophy deals from `tla_trophies`, deal seeds
  40900–40931. Each deal crosses seats and decks for four games against the
  heuristic under closed decklists. Every arm must finish all 128 games.
- The trained `w160l8` (6,490,722 parameters, sha256 `26ff27b76cff...`) is the
  raw update-2000 checkpoint from `tla_trophies_colab_500k_v2/w160l8@40902`.
  It scores 113–0–15 against the heuristic across 26,601 total game decisions
  (11,774 checkpoint decisions, 44.3%).
- The seeded `w384l8` (33,752,450 parameters, sha256 `d89c4ee7c0cb...`) uses
  the same eight-layer frontier model with width 384 and random seed 1. As an
  untrained policy it loses quickly (13–0–115 against the heuristic) across
  25,609 total game decisions (7,861 checkpoint decisions, 30.7%), so its
  games/hour reflects shorter policy-acting sequences rather than trained game
  length.
- Each arm runs sequentially in one process with one Torch CPU thread and the
  real evaluation loader. The Apple arms use float32. Model loading and deal
  construction are outside the timer. Timing includes arena admission,
  decision preparation, gameplay, recording, replay verification, and writing
  retained evidence.
- Forward time includes host-to-device transfer and synchronous readback of
  logits. Replay time comes from the arena's replay receipts. Other arena time
  is the remaining wall time, including observation preparation, viewer frames,
  and native steps. Forward batch size counts only decisions served by the
  checkpoint. A 256-slot arm on this 32-deal corpus has at most 128 live games.
- The runs did not sample hardware GPU utilization. Forward time measures the
  full loader call, including host work.

## Apple Silicon results

Every Apple arm finished 128/128 games with 128/128 replay passes and exact
leg-for-leg parity (identical winners, scores, decision counts, and checkpoint
forward row totals) against CPU scalar.

### Trained `w160l8` (6.49M parameters, 11,774 policy rows)

| Arm | Slots | Games/hr | vs CPU-1 | Wall (s) | Forward (s) | Fwd rows/s | Other arena (s) | Replay (s) | Fwd calls | Mean / max rows | Limiting stage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CPU scalar | 1 | 749 | 1.00× | 615.2 | 362.5 (58.9%) | 32.5 | 152.8 (24.8%) | 99.9 (16.2%) | 11,774 | 1.00 / 1 | `forward` |
| CPU vector | 64 | 857 | 1.14× | 537.4 | 346.9 (64.5%) | 33.9 | 96.0 (17.9%) | 94.5 (17.6%) | 746 | 15.78 / 39 | `forward` |
| MPS scalar | 1 | 1,256 | 1.68× | 366.9 | 119.1 (32.5%) | 98.9 | 149.1 (40.6%) | 98.7 (26.9%) | 11,774 | 1.00 / 1 | `other_arena` |
| MPS vector | 16 | 1,942 | 2.59× | 237.3 | 44.7 (18.8%) | 263.4 | 99.1 (41.7%) | 93.5 (39.4%) | 1,873 | 6.29 / 13 | `other_arena` |
| MPS vector | 64 | 1,989 | 2.66× | 231.7 | 39.6 (17.1%) | 297.3 | 97.3 (42.0%) | 94.8 (40.9%) | 746 | 15.78 / 39 | `other_arena` |
| MPS vector | 256 | 1,978 | 2.64× | 233.0 | 39.8 (17.1%) | 295.9 | 97.0 (41.6%) | 96.2 (41.3%) | 629 | 18.72 / 69 | `other_arena` |

### Seeded `w384l8` (33.75M parameters, 7,861 policy rows)

| Arm | Slots | Games/hr | vs CPU-1 | Wall (s) | Forward (s) | Fwd rows/s | Other arena (s) | Replay (s) | Fwd calls | Mean / max rows | Limiting stage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CPU scalar | 1 | 782 | 1.00× | 589.2 | 346.8 (58.9%) | 22.7 | 144.7 (24.6%) | 97.7 (16.6%) | 7,861 | 1.00 / 1 | `forward` |
| CPU vector | 64 | 873 | 1.12× | 528.1 | 331.0 (62.7%) | 23.7 | 101.7 (19.3%) | 95.3 (18.1%) | 901 | 8.72 / 51 | `forward` |
| MPS scalar | 1 | 1,344 | 1.72× | 342.8 | 96.1 (28.0%) | 81.8 | 146.3 (42.7%) | 100.4 (29.3%) | 7,861 | 1.00 / 1 | `other_arena` |
| MPS vector | 16 | 1,747 | 2.23× | 263.7 | 61.9 (23.5%) | 126.9 | 106.0 (40.2%) | 95.8 (36.3%) | 1,934 | 4.06 / 14 | `other_arena` |
| MPS vector | 64 | 1,882 | 2.41× | 244.9 | 52.0 (21.3%) | 151.1 | 99.7 (40.7%) | 93.1 (38.0%) | 901 | 8.72 / 51 | `other_arena` |
| MPS vector | 256 | 1,841 | 2.35× | 250.3 | 50.9 (20.3%) | 154.5 | 102.6 (41.0%) | 96.8 (38.7%) | 734 | 10.71 / 96 | `other_arena` |

## Findings

- **Vector stepping on MPS moves end-to-end throughput by 2.41–2.66× over CPU
  batch-1** (and 1.40–1.58× over MPS batch-1): `w160l8` rises from 749 to
  1,989 games/hr and `w384l8` rises from 782 to 1,882 games/hr at 64 slots.
- **Batched MPS cuts forward time 6.7–9.2×.** At 64 slots, `w160l8` forward
  drops from 362.5 s (32.5 rows/s) to 39.6 s (297.3 rows/s, 17.1% of wall
  time), and `w384l8` forward drops from 346.8 s (22.7 rows/s) to 52.0 s
  (151.1 rows/s, 21.3%). On single-threaded CPU, vector batching barely changes
  forward throughput (32.5 → 33.9 rows/s at `w160l8`; 22.7 → 23.7 rows/s at
  `w384l8`), so CPU vector-64 gains only 12–14% overall.
- **Vector stepping cuts non-forward arena host time by ~31–37%** even on CPU
  (`other_arena` drops from 152.8 s to 96.0 s at `w160l8`, and 144.7 s to
  101.7 s at `w384l8`) by preparing collated v11 CSR `ObservationBatch` rows
  rather than encoding and admitting dense observation dicts one decision at a
  time.
- **Host arena work and replay verification now dominate (~79–83% of wall
  time).** Once MPS vector stepping reduces forward to 40–52 s, `other_arena`
  (97–103 s, ~41%) and sequential `replay` verification (93–97 s, ~38–41%)
  account for ~192–200 s of the ~232–250 s run. In a single process, further
  accelerator speedups above ~2,000 games/hr are capped by host recording and
  replay cost; multi-process game workers sharing one GPU agent process (Etude
  EXP-77 `play_many`) are needed to scale past that host ceiling.
- **64 slots gave the highest measured throughput on MPS.** Going
  from 16 to 64 slots increases mean rows per forward (6.29 → 15.78 at
  `w160l8`; 4.06 → 8.72 at `w384l8`) and trims forward time by 5–10 s. Going
  from 64 to 256 slots (capped at 128 active games by the 32-deal corpus)
  leaves wall time flat within run noise. Mean batch size stays below slot
  count because the game process picks heuristic actions separately (leaving
  44.3% of `w160l8` decisions and 30.7% of `w384l8` decisions on the checkpoint)
  and active slots drain at the end of the 128-game batch.

## MLX on Apple Silicon

At `d2012147d4` (2026-11-27), MLX 0.32.4 ran both checkpoints in float32
with 64 vector slots on the same M4 Max. The comparison reuses the CPU
scalar and MPS vector-64 receipts above, with the same checkpoint bytes and
32 deals per arm. Each arm ran once. The CPU and MPS timings come from an
earlier session on the same host.

| Checkpoint | CPU scalar games/hr | MPS vector-64 games/hr | MLX vector-64 games/hr | MLX vs CPU | MLX vs MPS | MLX wall (s) | MLX forward (s) | MLX other arena (s) | MLX replay (s) | MLX mean / max rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trained `w160l8` | 749 | 1,989 | 2,033 | 2.71× | 1.022× | 226.7 | 32.7 | 98.6 | 95.4 | 15.78 / 39 |
| Seeded `w384l8` | 782 | 1,882 | 1,915 | 2.45× | 1.018× | 240.6 | 39.9 | 102.8 | 97.9 | 8.72 / 51 |

All 128 games per MLX arm passed replay. Every leg matched CPU scalar and
MPS vector-64 on deal and player seeds, actions, selected offers, frame and
state digests, winner, score, and decision count. The checkpoint forward row
counts also matched (11,774 and 7,861).

MLX spent 17.5% less time in forwards than MPS on `w160l8` and 23.4% less on
`w384l8`, reaching 360 and 197 policy rows per second, respectively. Arena
work outside the forward was the largest stage for both models. Together,
that work and replay took 83–86% of wall time, leaving a measured 1.8–2.2%
end-to-end gain over MPS across these single runs.

## RunPod L4

At `966e8ff296` (2026-11-27), the benchmark ran on one RunPod NVIDIA L4
with an AMD EPYC 9254 host, Linux 6.8, driver 595.112.07, and PyTorch
2.15.0+cu132. Both models used the checkpoint bytes from the Apple arms.
The on-pod CPU baselines and the four CUDA arms ran sequentially with one
Torch CPU thread. Comparisons in this section use the on-pod baseline for
each model at the same revision.

| Checkpoint | Arm | Games/hr | Wall (s) | Forward (s) | Other arena (s) | Replay (s) | Forward rows | Mean / max rows | Limiting stage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Trained `w160l8` | CPU scalar float32 | 293 | 1,570.7 | 1,353.8 | 164.8 | 52.1 | 11,209 | 1.00 / 1 | `forward` |
| Trained `w160l8` | CUDA vector-64 float32 | 3,648 | 126.3 | 24.0 | 58.5 | 43.9 | 11,209 | 18.59 / 36 | `other_arena` |
| Trained `w160l8` | CUDA vector-64 bf16 | 3,192 | 144.4 | 40.5 | 59.0 | 44.8 | 11,252 | 18.66 / 38 | `other_arena` |
| Seeded `w384l8` | CPU scalar float32 | 195 | 2,359.0 | 2,155.3 | 152.9 | 50.8 | 6,712 | 1.00 / 1 | `forward` |
| Seeded `w384l8` | CUDA vector-64 float32 | 3,380 | 136.3 | 29.5 | 64.9 | 42.0 | 6,712 | 9.91 / 54 | `other_arena` |
| Seeded `w384l8` | CUDA vector-64 bf16 | 3,908 | 117.9 | 12.6 | 63.6 | 41.7 | 6,712 | 9.91 / 54 | `other_arena` |

Float32 CUDA delivered 12.4× the CPU baseline throughput on `w160l8`
and 17.3× on `w384l8`. Forwards were the limiting stage in both CPU arms.
Arena work and replay took 72–89% of time across the four CUDA arms.
Bfloat16 forwards took 43% as long on `w384l8`, raising whole-run throughput
by 16%. On `w160l8`, bfloat16 forwards took 1.69× as long and throughput fell
by 12%. Each figure comes from one arm on one worker.
The [same-batch L4 profile](eval_precision_profile.md) identifies the attention
backend crossover and measures the spread across three repeats per arm.

All 768 games passed Command replay. Both float32 CUDA arms matched their
CPU baselines on all 128 action traces and scores, as did `w384l8` bf16.
The trained bf16 arm kept the same seeds and deck pairings and matched
117 traces and 127 scores. Both bf16 arms declared
`etude-policy-bf16-auto-v1` in their retained registrations.

Etude rental `mtg497-l4-d7fe257a1d5b` used `--max-usd 5` and ended at 18:15
UTC. Its launcher recorded USD 0.6441 billed plus approximately USD 0.1802
pending. RunPod confirmed the pod was gone. The local receipts and per-leg
comparison are under `.runs/eval-throughput/l4-966e8ff296/`.

## Gate 1 on Apple Silicon

The managed TLA trophy callback ran at `92a578b417` on the M4 Max with a fresh
native extension (sha256 `2dbae64fbde0...`). Each float32 arm used 64 slots,
one game process, and 15 inference threads. The panel used the same checkpoint
bytes and held-out deck pairings as above, under the managed `tla-trophies`
arena's seed derivation. The timer includes the Etude run and result delivery.
EXP-77 `c5923cf` used its shared socket with placement set by the harness because
its automatic accelerator detection is NVIDIA-only. 6db832 `49b085a` selected
its direct inference thread through ordinary Etude placement.

| Checkpoint | Transport | Backend | Games/hr | Wall (s) | Forward calls | Mean rows/forward | Forward round trips (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Trained `w160l8` | EXP-77 socket | MLX | 4,749 | 97.0 | 731 | 16.61 | 31.5 |
| Trained `w160l8` | EXP-77 socket | MPS | 4,009 | 115.0 | 731 | 16.61 | 46.7 |
| Trained `w160l8` | 6db832 direct | MLX | 5,091 | 90.5 | 731 | 16.61 | 26.0 |
| Trained `w160l8` | 6db832 direct | MPS | 4,344 | 106.1 | 731 | 16.61 | 41.2 |
| Seeded `w384l8` | EXP-77 socket | MLX | 4,930 | 93.5 | 559 | 12.11 | 34.6 |
| Seeded `w384l8` | EXP-77 socket | MPS | 4,377 | 105.3 | 559 | 12.11 | 46.9 |
| Seeded `w384l8` | 6db832 direct | MLX | 5,096 | 90.4 | 559 | 12.11 | 30.2 |
| Seeded `w384l8` | 6db832 direct | MPS | 4,607 | 100.0 | 559 | 12.11 | 40.8 |

All 1,024 games passed replay. Each model's four arms agreed on every deal and
player seed, selected action, offer, frame digest, state digest and final
score. The trained model won 115 of 128 games and used 12,140 policy rows in
each arm. The seeded model won 9 of 128 and used 6,770 rows.

Direct mode gained 3.4–8.4% over the socket at the same backend. At
`49b085a`, Etude pickled the `Prepared` dataclass and its arrays in-band,
totaling 4.13 GB per trained-model arm and 2.44 GB per seeded-model arm.

An initial run on the older local engine build produced 23 wall-clock
timeouts while other deals were being replayed. The regression test and
`92a578b417` move the slot budget to live decision rounds. The reported
measurements all use the rebuilt engine and the corrected clock.

### Gate 1 with zero-copy inputs

The M4 Max rerun used Etude 6db832 at `d876a7b`, Manabot's contiguous
preparation change `f3b00a846`, and the local engine extension (SHA256
`e2bab7ce2570…`). It kept the same checkpoint bytes, deal and environment
identity, 64 slots, and 15 inference threads. The first run with five field
fixes still copied `effects.detail_kinds` on rounds with live effects. The
measurements below include its fix.

| Checkpoint | Backend | Games/hr | Wall (s) | Mean rows/forward | Forward round trips (s) | Array transfers by pointer | In-band MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trained `w160l8` | MLX | 4,818 | 95.6 | 16.61 | 31.4 | 56,979 | 14.23 |
| Trained `w160l8` | MPS | 4,522 | 101.9 | 16.61 | 41.3 | 56,979 | 14.23 |
| Seeded `w384l8` | MLX | 5,486 | 84.0 | 12.11 | 30.2 | 45,563 | 11.79 |
| Seeded `w384l8` | MPS | 4,865 | 94.7 | 12.11 | 42.0 | 45,563 | 11.79 |

All 512 games replayed and matched their original direct arms leg for leg
on seeds, actions, offers, frame and state digests, and scores. Every arm
recorded zero copied input arrays and zero socket bytes. A separate 64-row
native compact-attention input preserved the memory addresses of all 68
array leaves through the codec. In-band bytes carry the remaining Python
structure. Work outside forward round trips still took 56–67% of wall time.
The timings came from separate runs and do not isolate the effect of
transport on games/hour.

### Torch compilation on MPS

A Torch 2.15 probe used the trained `w160l8` checkpoint and prepared opening
observations with 12, 17 and 16 rows. Full-graph compilation failed at the
policy's binding check. Allowing graph breaks matched eager logits within
`1e-5`. The first compiled call took 19.0 s from a cold cache. Over 36 warm
calls with synchronous logits readback, eager took 1.315 s and compiled took
1.620 s. The managed loader uses eager execution.

## Published SDK smoke

On 2026-11-28, the published Etude SDK 0.5.0 ran two held-out deals with
the trained `w160l8` checkpoint and shared MPS inference. All eight games
replayed in the float32 run and in a bf16 run limited to one game process
and one held match. The limited worker took the second deal after yielding
the first. Both bf16 results recorded `etude-policy-bf16-auto-v1`.

## Managed batching (MTG-514)

The managed panel at `711c2189c1` used the locked Etude SDK 0.5.0 and a fresh
release engine on each host. Every arm used the same seeded `w384l8`
checkpoint (SHA-256 `0eed3a55b17c6e6bdcb13157452b523728b9071c5d24e6132116519c8a7abef5`)
and the first 128 held-out TLA trophy deals, four crossed legs per deal.
Native heuristic stepping, compact traces, and background Command replay
were enabled throughout.

### RunPod L4

The CUDA arms ran in bf16 on one NVIDIA L4 with driver 595.112.07, Torch
2.15.0+cu132, and an AMD EPYC 7542 host. The 13.6-CPU container quota yielded
12 Etude game processes and one shared agent process. In the 64-slot arms
each worker played 10–11 deals (40–44 legs). The vector could seat all of
those legs at once, so these arms measured a fill and drain. Only the
eight-slot arm exercised backfill. One-minute host load shows the whole
Linux host at the start and end of each arm.

Mean rows weights each forward call equally. Row-weighted mean gives a call
with `r` rows weight `r`, so it describes the batch size experienced by a
policy row. The p50 and p90 use the upper observed size when the percentile
falls between calls.

| Arm (slots / max batch / replay threads) | Wall (s) | Games/hr | Forward | Queue wait | Mean rows | Row-weighted mean | p50 / p90 rows | Peak rows | Host load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Reference (64 / 32 / 2) | 65.33 | 28,215 | 68.0% | 4.2% | 25.26 | 33.72 | 28 / 44 | 44 | 6.81 → 7.86 |
| 64 / 64 / 2 | 63.72 | 28,926 | 70.5% | 4.2% | 31.42 | 44.34 | 40 / 56 | 64 | 7.71 → 8.66 |
| 64 / 128 / 2 | 63.38 | 29,082 | 72.9% | 4.3% | 48.80 | 103.53 | 17 / 128 | 128 | 8.37 → 8.66 |
| 8 / 128 / 2 | 63.95 | 28,822 | 71.9% | 3.2% | 35.30 | 45.75 | 40 / 56 | 88 | 8.66 → 13.33 |
| 64 / 128 / 1 | 66.98 | 27,520 | 71.3% | 4.2% | 48.99 | 103.12 | 19 / 128 | 128 | 12.74 → 11.83 |
| 64 / 128 / 2 repeat | 65.12 | 28,305 | 71.7% | 4.3% | 48.99 | 102.90 | 20 / 127 | 128 | 11.99 → 13.38 |
| Reference repeat | 65.03 | 28,344 | 69.8% | 4.2% | 25.44 | 33.83 | 28 / 44 | 44 | 12.79 → 11.03 |
| 64 / 64 / 2 repeat | 64.00 | 28,800 | 70.4% | 4.5% | 31.34 | 44.53 | 40 / 57 | 64 | 8.68 → 8.55 |

The reference reached 44 rows when a worker sent all 44 live slots in one
prepared request. Etude applies the cap when merging requests. Widening it
to 128 nearly doubled the observed mean rows and left the warmed repeat
0.09 seconds slower than the reference. The first reference spent 5.68
seconds loading the checkpoint, compared with 3.65–3.90 seconds on the
repeats. Account for that startup difference when comparing whole-run times.
The 64-row repeat saved 1.6% against the warmed reference. The measured
gain fell below the 2% default-change threshold. Both the eight-slot arm
and the one-thread arm trailed the 64-slot, two-thread arm at 128 rows.
Use 64 slots, a 32-row merge limit, and two replay threads. Queue wait
stayed between 3.2% and 4.5%, below the 15% threshold for two-wave stepping.

All 6,144 L4 games passed Command replay. Every arm agreed with the
reference on the seeds, deck assignments, actions, pre-decision digests,
endings, winners, and scores of all 512 legs. The compressed card-evidence
bytes in Etude's sealed blocks matched the SHA-256 references in the deal
receipts.

Etude rental `exp73-layout-gpu-ae27f81df0a9` used a USD 5 cap and recorded
about USD 0.29 at close. RunPod confirmed deletion on 2026-11-29 at 02:12 UTC.

### Retention on L4

The 128-deal run wrote a trace shard and an aggregate JSONL for each deal.
Rewriting all 128 shards once with `write_trace` on the same host's
`/dev/shm` took a median 0.22 seconds over three attempts and reproduced
each SHA-256 digest. It included serialization, fsync, and hashing for
16.31 MB of JSONL.

Recompressing the 512 exact card-evidence payloads from the sealed Etude
blocks serially took 3.93 seconds at gzip level 9, 2.48 at level 6, and 1.02
at level 1 (medians of three attempts). The resulting sizes were 7.20 MB,
7.53 MB, and 9.87 MB. The managed runs compress evidence on background
replay threads while the games continue.

| Gzip level | Wall (s) | Games/hr | Concurrent replay sum (s) | Host load |
| --- | ---: | ---: | ---: | --- |
| 6 | 65.44 | 28,166 | 42.36 | 7.90 → 8.14 |
| 1 | 62.98 | 29,268 | 38.85 | 8.05 → 9.74 |
| 9 (reference) | 63.12 | 29,203 | 41.29 | 9.36 → 8.99 |
| 1 repeat | 64.03 | 28,785 | 40.64 | 11.12 → 11.59 |

Level 1 saved 0.2% against the matched reference, then took 1.5% longer on
its repeat. It produced 37% more compressed bytes in the serial profile.
Use both JSONL trace files per deal and gzip level 9 for card evidence.

### M4 Max

The managed MPS reference ran the same 128 deals in float32 with 64 slots, a
32-row merge limit, two replay threads per worker, and 15 game processes.
It completed 512 games in 300.56 seconds (6,133 games/hour). Forwards occupied
78.1% of wall and queue wait 1.1%. The mean was 23.42 rows per forward and
28.99 rows when weighted by batch size. The p50 was 27, the p90 was 36, and
the peak was 36. All 25,133 checkpoint decisions passed replay. The
one-minute load moved from 11.17 to 16.04 on the 16-core
host. Other builds and evaluation work ran during the arm, and reported GPU
utilization was 93% after it exited. Treat the run as exploratory. The quiet
MPS and MLX comparison is pending.

The measuring checkout retains the run summaries, Etude batch and worker
logs, sealed blocks, replay receipts, and comparison under
`.runs/eval-throughput/mtg514/`.

## Reproduce

Install the evaluation and artifact dependencies with
`uv sync --locked --extra evaluation --extra artifacts`. Add `--extra mlx` on
Apple Silicon for the MLX arm. The commands below use the environment from
that sync.

Fetch the corpus and the trained policy into local files.

```bash
uv run --no-sync python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
doppler run -p manabot -c prd -- \
  uv run --no-sync etude fetch 'tla_trophies_colab_500k_v2/w160l8@40902' \
  policies/00002000-raw.safetensors .runs/eval-throughput/policy
```

Use a fresh output directory for each arm. The default creates the seeded
`w384l8` checkpoint in that arm's directory. Reuse that file with
`--checkpoint` to hold the bytes fixed across arms. The driver uses the
trophy runner's 120-second game budget.

```bash
uv run --no-sync python -m experiments.eval_throughput --deals 32 --workers 1 \
  --output-dir .runs/eval-throughput/w384-mps-64 --device mps --runner vector \
  --precision float32 --slots 64
uv run --no-sync python -m experiments.eval_throughput \
  --output-dir .runs/eval-throughput/w160-cpu-scalar --device cpu --runner scalar \
  --precision float32 --checkpoint .runs/eval-throughput/policy/00002000-raw.safetensors
uv run --no-sync python -m experiments.eval_throughput --deals 32 --workers 1 \
  --output-dir .runs/eval-throughput/w160-mlx-64 --device mlx --runner vector --slots 64 \
  --precision float32 --checkpoint .runs/eval-throughput/policy/00002000-raw.safetensors
uv run --no-sync python -m experiments.eval_throughput --deals 32 --workers 1 \
  --output-dir .runs/eval-throughput/w160-l4-bf16 --device cuda --runner vector --slots 64 \
  --precision bf16 --checkpoint .runs/eval-throughput/policy/00002000-raw.safetensors
```

On the L4 host, run the scalar CPU baseline and both CUDA precision arms with
each checkpoint, keeping the same checkpoint file and 32 deals. Use
`--precision float32` and a fresh output directory for the other CUDA arm.

The historical Etude SDK 0.5.0 managed L4 runner used the seeded `w384l8`
checkpoint and this command. The current runner has no `--max-batch` option.

```bash
uv run --no-sync python -m experiments.eval_throughput \
  --output-dir .runs/eval-throughput/managed-l4-reference --device cuda \
  --runner managed --deals 128 --precision bf16 --slots 64 --max-batch 32
```

Reuse the reference's `w384l8.safetensors` with `--checkpoint` and a new
`--output-dir` for each managed arm. Repeat the reference and the leading
candidate after the host has warmed up.

The CLI writes `summary.json` alongside the per-deal diagnostics in `arena/`.
The current managed runner uses `EvalRun.play_batch`, keeps worker reports
under `workers/`, and identifies the sealed Etude run as `etude_run` in the
summary. Historical 0.5.0 runs used a Unix socket for shared inference and
retained batch and game worker receipts at `etude_artifacts`.
The historical Gate 1 harness, receipts,
and per-leg comparison are under `.runs/eval-throughput/gate1-92a578b417/`.
The zero-copy rerun uses the same harness with the original environment digest
held fixed and an editable 6db832 at `d876a7b`. Its receipts and comparison
are under `.runs/eval-throughput/gate1-all-arrays/`.
