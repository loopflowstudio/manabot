# Faster paired evaluation without dropping replay

**Vector play with native heuristic turns and background replay made
full-game evaluation much faster.** The right precision and layout depend
on the checkpoint. On an L4, compact CUDA evaluation was 2.487× faster
for the trained `w384l8` champion, but only 1.020× for the small trophy
policy. Compact and padded champion runs had the same aggregate score
even though four game winners changed.

Early M4 Max vector play with inline replay reached 1,989 games/hour on
trained `w160l8`, up from 749 on CPU scalar. With native heuristic turns
and replay behind play, a later MPS panel reached 11,959 games/hour and
spent 85% of wall time in forwards. The cohorts differ across revisions,
so these rates show the change in the pipeline, not an isolated speedup.
Within the native panel the float32 vector arms matched the scalar
reference leg for leg, and all 1,280 games passed Command replay.

## Maximum-throughput evaluation recipes

These are measured starting points, not a single hardware ranking.
Some panels time end to end and others start after load. Seeded wide
policies also take different decisions and do not stand in for trained
wide checkpoints. The standalone setup uses two replay threads and 64
slots per worker.

| Host | Checkpoint | Device / precision | Workers | Replay-verified games/hour |
| --- | --- | --- | ---: | ---: |
| M4 Max | Trained `w160l8` | MLX / bf16 | 2 | 27,584 end to end |
| M4 Max | Seeded `w384l8` | MLX / bf16 | 2 | 25,294 end to end |
| M1 mini | Trained `w160l8` | MLX / bf16 | 2 | 4,300 end to end |
| M1 mini | Seeded `w384l8` | MLX / bf16 | 2 | 3,025 end to end |
| RunPod L4 | Trained `w160l8` | CUDA / float32 | 1 | 12,099 after load |
| RunPod L4 | Seeded `w384l8` | CUDA / bf16 | 4 | 29,945 end to end |

On the M4 Max, two-worker defaults beat one worker at both widths:
23,078 → 27,181 games/hour trained and 18,302 → 25,294 seeded. All 512
games replayed per arm. Seeded legs matched every action, digest and
winner. Trained runs diverged even at the same worker count, where
different backfill timing can change forward batch composition. Peak RSS
for the fastest two-worker arms was 0.94–0.96 GB per trained worker and
1.17–1.19 GB per seeded worker. The Mini and four-worker L4 rows come
from the older independent-process sweep.

## Trained TLA checkpoints on RunPod L4 (MTG-693)

Three timed pairs per model used the same checkpoint bytes and 128
held-out deals per arm, with four workers, 64 slots and two replay threads
per worker. Wall time includes fresh workers and model load.

| Checkpoint | Padded games/hour (3 pairs) | Compact games/hour (3 pairs) | Median paired speedup |
| --- | --- | --- | ---: |
| Trophies `w64l2` u1000, fp32 | 49,811 / 48,866 / 50,573 | 50,800 / 51,786 / 50,258 | 1.020× |
| Champion `w384l8` u800, bf16 | 14,005 / 14,007 / 14,123 | 34,676 / 34,838 / 36,018 | 2.487× |

Width 64 matched all 46,320 Commands per pair. At champion width, 26
of 512 games diverged at a checkpoint choice in each pair. Two wins
became losses and two losses became wins. The paired score change was
0.00 points (95% deal interval −0.781 to +0.781), and padded repeats
matched every Command and winner. All 512 games per arm replayed.
Regrouping the same champion inputs through padded produced the same
maximum logit delta (0.125) as compact, so changed batch composition
can matter without changing layouts.

Separate diagnostics found that compact champion inputs cut transferred
bytes from 34.66 to 5.73 GB and summed worker model time from 385.46 to
105.62 seconds. Width 64 transferred 22.87 → 4.98 GB but its summed
model time barely changed (51.45 → 53.67 seconds). Keep compact (bucketed
shapes plus live attention tokens) on CUDA and use `--layout padded`
for the reference. [Width-64 profile](eval_throughput_l4_w64.svg) ·
[Champion profile](eval_throughput_l4_w384.svg)

MLX keeps trimmed attention columns. On small M4 Max captures, live tokens
came within −6% to +6% of the batched layout, while both compact layouts
were 2.2–4.1× faster than padded. The bf16 learner-loss discrepancy
also appeared in padded inputs and came from critic rounding near a
canceling loss. The parity check now gates objective arithmetic and
reports the end-to-end bf16 loss. Fixed-row arithmetic differed by at
most 1.8e-5 on that probe.

## Etude synchronous worker smoke (MTG-527, November 29, 2026)

The M4 Max managed runner replayed 512 trained `w160l8` games at 18,799
games/hour versus 20,608 standalone. Both used two MLX bf16 workers, 64
slots and two replay threads each. Both managed workers selected Metal
from `ETUDE_EVAL_DEVICE` despite a CPU setting in the parent.

| Arm | Wall | Play games/hour | Mean / row-weighted forward batch | Peak RSS per worker |
| --- | ---: | ---: | --- | --- |
| Etude managed | 98.05 s | 20,521 | 45.63 / 60.25 | 0.92, 0.93 GB |
| Standalone vector | 89.44 s | 21,340 | 48.03 / 60.31 | 0.89, 0.85 GB |

Actions and state digests matched on 486 legs. Terminal records matched
on 487 and scores on 509. All 26 first action differences started from
the same pre-decision digest and policy RNG seed. The arms used different
forward batches and ran under different host load. The smoke exercised
one wave per worker, so it does not isolate pool overhead or measure
back-to-back waves. Keep Etude's pool for checkpoint bucketing, retries
and performance records, and revisit throughput with matched load and
more than one wave.

## Full-game precision defaults (MTG-513)

Each arm played 32 crossed held-out deals (128 games). Below are post-load
games/hour, with medians of three Apple repeats and single L4 readings.

| Device | Trained `w160l8`, float32 → bf16 | Seeded `w384l8`, float32 → bf16 |
| --- | ---: | ---: |
| M4 Max MLX | 13,550 → 19,819 | 12,985 → 17,847 |
| M4 Max MPS | 11,430 → 11,184 | 10,750 → 11,076 |
| RunPod L4 CUDA | 12,099 → 8,289 | 11,220 → 20,122 |

This supports bf16 on MLX, float32 on MPS, and head-aligned bf16 on CUDA.
The [same-batch L4 profile](eval_precision_profile.md) explains the
attention dispatch split. All 3,840 games replayed and every float32 arm
matched its scalar reference on all 128 legs. The seeded policy matched
every leg even in bf16. On the trained policy, bf16 MLX matched 106 action
traces and 127 scores. MPS matched 115 traces and CUDA 109, with all 128
scores matching on each. Select the reference configuration explicitly
when comparing exact behavior.

Compiled padded MLX attention saved 0.2% on seeded width 160 bf16 and
lost 1.1% at width 384. A parameter change exposed stale weights, so the
evaluation path dropped it. The float32 MLX figures in the table used
that earlier compiled path, while the bf16 path was eager.

## Managed batching (MTG-514)

This historical Etude 0.5.0 panel used one shared agent process on the L4,
with 12 game processes, a seeded `w384l8` bf16 policy and 512 legs per arm.
It is a different runner from the synchronous worker pool above.

| Slots / merge limit / replay threads | Games/hour | Wall | Row-weighted batch |
| --- | ---: | ---: | ---: |
| 64 / 32 / 2, reference | 28,215 | 65.33 s | 33.72 |
| 64 / 128 / 2 | 29,082 | 63.38 s | 103.53 |
| 64 / 128 / 1 | 27,520 | 66.98 s | 103.12 |
| 64 / 128 / 2, warm repeat | 28,305 | 65.12 s | 102.90 |
| 64 / 32 / 2, warm reference | 28,344 | 65.03 s | 33.83 |

Larger merges made batches much bigger but did not shorten the warmed
run. The limit applies to merges, so a single 44-row request still went
through at a limit of 32. Queue wait was only 3.2%–4.5%. All 6,144 L4
games replayed, and every arm matched seeds, actions, digests and scores
on all 512 legs. The rental cost about $0.29.

Keep 64 slots, a 32-row merge limit and two replay threads for that
shared path. Gzip level 1 produced 37% more bytes than level 9 on the
same evidence without a repeatable wall-time win. Keep level 9 and both
per-deal trace files. Revisit batching if queue wait becomes material
or a larger replay-verified panel shows a repeatable speedup.

## Reproduce

Use the [driver](../eval_throughput.py) with a release engine and the
evaluation and artifact extras (also `--extra mlx` for MLX). Run GPU panels
on their measured hosts. Fetch the trophy corpus and trained checkpoint:

```sh
doppler run -p manabot -c prd -- \
  uv run --no-sync python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
doppler run -p manabot -c prd -- \
  uv run --no-sync etude fetch 'tla_trophies_colab_500k_v2/w160l8@40902' \
  policies/00002000-raw.safetensors .runs/eval-throughput/policy

uv run --no-sync python -m experiments.eval_throughput \
  --output-dir .runs/eval-throughput/repeat-l4-f32 --device cuda \
  --runner vector --deals 32 --workers 1 --slots 64 --replay-workers 2 \
  --precision float32 --checkpoint .runs/eval-throughput/policy/00002000-raw.safetensors
```

Use a fresh directory per arm. Omitting `--checkpoint` creates a seeded
wide policy, which can then be reused across comparisons. `summary.json`
records rate and batching; `arena/` holds deal diagnostics. The historical
shared runner's `--max-batch` option is absent from the current driver.
Retained comparisons live under `.runs/eval-throughput/` (MTG-513, MTG-514,
MTG-523 and MTG-527) and in the MTG-693 Etude jobs.
