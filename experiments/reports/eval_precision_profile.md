# When bf16 helps CUDA evaluation

**Head width explains the L4 precision split.** On identical batches,
bf16 slowed the trained `w160l8` forward from 39.13 to 66.32 ms and sped
the seeded `w384l8` forward from 44.63 to 18.12 ms. The 20-wide heads
fell back to math attention. The 48-wide heads used memory-efficient
attention. The defaults keep float32 for unaligned heads.

## The same work, timed at both precisions

The [full-game comparison](eval_throughput.md#full-game-precision-defaults-mtg-513)
lets each precision play its own games. Here we first captured float32
games against the native heuristic, verified all 128 games per checkpoint,
and timed identical input batches at both precisions on one L4. The table
gives means over two uninstrumented repeats. Memory is peak live CUDA
allocation.

| Checkpoint | Precision | Calls | Rows/call | Transfer / forward / readback (ms) | Peak MiB | Attention |
| --- | --- | ---: | ---: | --- | ---: | --- |
| Trained `w160l8` | float32 | 603 | 18.59 | 1.24 / 39.13 / 0.17 | 621.7 | Native MHA |
| Trained `w160l8` | bf16 | 603 | 18.59 | 1.33 / 66.32 / 0.23 | 712.9 | SDPA math |
| Seeded `w384l8` | float32 | 691 | 9.76 | 0.95 / 44.63 / 0.15 | 1,120.1 | Native MHA |
| Seeded `w384l8` | bf16 | 691 | 9.76 | 0.96 / 18.12 / 0.12 | 639.9 | Memory-efficient SDPA |

In four sampled larger calls, narrow-model bf16 saved 8.64 ms in linear
and MLP work but added 48.13 ms in attention. Its math path used FP32
GEMMs and separate masking and softmax kernels. Wide-model attention
fell from 33.65 to 9.27 ms and linear/MLP work from 41.48 to 11.39 ms.
The transfer and readback figures in the table show that a copy
bottleneck does not explain the split.

## Change the heads without changing the width

The seeded controls preserve the trained checkpoint's observation
contract. These ratios are bf16 time divided by float32 time on
identical rows, so below one means bf16 was faster.

| Checkpoint | Head width | bf16 attention | 1 row | 4 rows | 16 rows | 64 rows |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Trained `w160l8` | 20 | Math | 1.61× | 1.47× | 1.72× | 1.70× |
| Seeded `w160`, 5 heads | 32 | Efficient | 1.16× | 1.16× | 0.64× | 0.44× |
| Seeded `w160`, 4 heads | 40 | Efficient | 1.20× | 1.08× | 0.49× | 0.35× |
| Seeded `w256l8` | 32 | Efficient | 1.15× | 0.69× | 0.36× | 0.34× |
| Seeded `w288l8` | 36 | Math | 1.54× | 1.25× | 1.28× | 1.21× |
| Seeded `w384l8` | 48 | Efficient | 0.95× | 0.63× | 0.35× | 0.34× |

Alignment to eight explains the dispatch in these cases, but alignment
alone does not guarantee a batch-one speedup. The first clear win was
at four rows for the wider aligned models and 16 for the aligned
width-160 controls.

Casting projection weights once preserved every legal bf16 logit on
both captures. It moved the wide model from 18.12 to 15.48 ms/call and
639.9 to 585.9 MiB, but barely helped the narrow model (66.32 → 65.23 ms).
It also changed the selected CUDA GEMM kernel. Leave that variant
experimental until parity has been checked across GPUs and batch shapes.

## What happened in real games

Three arena repeats per precision and checkpoint played 128 games each.
All 1,536 games replayed, but each precision followed its own actions.
Mean wall time went from 124.07 to 139.89 seconds for the trained
checkpoint (−11.3% games/hour) and from 126.60 to 111.07 seconds for the
seeded one (+14.0% games/hour). The wide forward gain is larger than the
arena gain because preparation, game play and verification still take
time.

Keep the hardware- and head-aware precision selection. Revisit at new
batch sizes, on a different CUDA generation, or after a change to
attention dispatch. Pair a fixed-batch profile with full-game replay
so the timing difference and the gameplay difference stay separable.

## Reproduce

Fetch the corpus and trained policy using the
[throughput setup](eval_throughput.md#reproduce). Capture and replay with
the [profile driver](../eval_precision_profile.py) on a CUDA host. Reuse
the capture for `--variant float32` and `--variant bf16`, with a fresh
output directory each time.

```sh
trained=.runs/eval-throughput/policy/00002000-raw.safetensors
profile=.runs/eval-precision-profile
uv run --no-sync python -m experiments.eval_precision_profile capture \
  --checkpoint "$trained" --device cuda --batches "$profile/trained.batches" \
  --output-dir "$profile/capture-trained"
uv run --no-sync python -m experiments.eval_precision_profile replay \
  --checkpoint "$trained" --device cuda --batches "$profile/trained.batches" \
  --variant bf16 --output-dir "$profile/replay-trained-bf16"
```

The retained traces and per-call timings are under
`.runs/eval-precision-profile/l4-a468879a7a/`. The historical run used
Etude SDK revision `d876a7b1` and recorded $0.0916 billed plus about
$0.6130 pending.
