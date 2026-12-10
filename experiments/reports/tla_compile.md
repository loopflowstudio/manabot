# CUDA self-play forward compilation

**Keep Inductor on by default for v11 CUDA training and cached evaluation.**
On one RunPod L4 the integrated path ran 1.30×–1.75× faster in steady state
across 0.97M–56.17M parameters. A cold compile took time to earn back:
the measured crossover ranged from about 11 to 41 updates. CPU, MPS and
debug forwards stay eager.

## Where the speed came from

The integrated benchmark ran eight updates per cell in a fresh process
with a cold compiler cache and a 256-row learner minibatch. It compared
the CUDA default to `eager_forward()`. Steady-state timing uses u3–u8
and includes collection and learning.

| Model | Params | Precision | Eager → compiled s/update | Speedup | Eager → compiled games/h | Cold overhead | Crossover |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `w64l4` | 0.97M | float32 | 24.17 → 17.31 | 1.40× | 38,253 → 53,437 | +267 s | ~u41 |
| `w160l8` | 6.87M | bf16 | 37.64 → 29.05 | 1.30× | 24,662 → 32,038 | +263 s | ~u33 |
| `w384l8` | 25.35M | bf16 | 52.99 → 34.14 | 1.55× | 17,403 → 27,065 | +289 s | ~u17 |
| `w512l12` | 56.17M | bf16 | 86.81 → 49.65 | 1.75× | 10,643 → 18,611 | +346 s | ~u11 |

For `w384l8`, inference fell from 22.13 to 8.59 seconds per update and
learning from 22.89 to 17.41. The early prototype repeatedly recompiled
GRU and data-dependent code. The integrated version leaves those paths
eager and caches separate forwards for inference and gradients. Width
160 still warmed through u5, then ran about 1.5×–1.6× faster than eager
over u6–u8.

All eight timing cells completed with zero rejected or skipped steps.
Peak reserved VRAM stayed within 0.5 GiB of eager across widths, while
compiled process-tree RSS reached 6.68–7.55 GiB. On the L4 the measured
rates project about 0.7–4.0 hours saved over 400 updates. Those projections
are not packed-GPU timings.

## Same-row v3 numerical check (`tla_compile/v3-parity-rerun@40901`)

Both paths kept exactly the same legal masks, produced finite logits,
values and gradients, and completed the clipped Adam step. On identical
bf16 inputs the eager repeat was exact. Fusion in the compiled path
introduced small rounding changes.

| Quantity | Maximum absolute difference against eager |
| --- | ---: |
| Collection legal logits across three calls | 9.16e-5 |
| Collection and learner critic values | 3.91e-3 |
| Learner legal logits | 7.63e-5 |
| Learner selected-action log ratios | 4.58e-5 |
| Unclipped gradient elements | 2.07e-3 |
| Minibatch loss | 2.95e-5 |

All four completed capture journals replayed, covering 1,242 actions.
All 28 completed sampled journals from the earlier v3 timing cells also
replayed to their recorded states and winners. Those checks support
numerical health and replay integrity. They do not compare long-run
playing strength. A separate feature check after timing hit an undersized
observation capacity in its eager fixture, not a compiled timing failure.

## When to use eager

Keep the portable compiler cache enabled. It loads locally first, can
restore from R2 on fresh machines, and keys on software, GPU, precision,
layout and forward source rather than checkpoint weights. Use
`MANABOT_TORCH_COMPILE=0` or `eager_forward()` for the reference path and
`MANABOT_COMPILE_CACHE=0` for a cold-cache measurement. Recheck the default
for short uncached workloads, a new GPU, or changes that add shape
specialization or contention on packed workers.

## Evidence

The [benchmark](../tla_compile.py) retained the integrated scale receipts
under `tla_compile/integrated-scale@0/out/` in the Etude job store. The
integrated rental was about $0.84, with about $2.68 spent across MTG-689.
