# The M1 mini is faster at baseline self-play on Torch CPU

**Keep padded float32 Torch CPU on the M1 mini.** It led end-to-end
self-play at all three widths, even when MLX collected decisions faster.
The important distinction here is collection speed versus the time it
takes to learn from the collection.

## Where the time went

Rates pool updates 2–4 and count learner decisions per second. Active time
is collection plus learning. All rows below use padded shapes and passed
the captured-update parity check.

| Width | Backend | Collection | Learning | Active |
| --- | --- | ---: | ---: | ---: |
| `w64l2` | Torch CPU float32 | 274.8 | 134.3 | **90.2** |
| `w64l2` | Torch MPS float32 | 127.1 | 65.3 | 43.1 |
| `w64l2` | MLX float32 | 189.4 | 27.3 | 23.9 |
| `w256l2` | Torch CPU float32 | 183.0 | 50.4 | **39.5** |
| `w256l2` | Torch MPS float32 | 78.5 | 53.4 | 31.8 |
| `w256l2` | MLX float32 | 202.4 | 10.3 | 9.8 |
| `w384l2` | Torch CPU float32 | 143.3 | 30.7 | **25.3** |
| `w384l2` | Torch MPS float32 | 64.4 | 29.9 | 20.4 |
| `w384l2` | Torch MPS bf16 | 58.9 | 37.1 | 22.8 |
| `w384l2` | MLX float32 | 147.6 | 6.7 | 6.4 |

At width 256, MLX led collection at 202.4 decisions/s but learned at 10.3,
versus 50.4 for Torch CPU. MPS had the opposite tradeoff: its learner
could match or beat CPU at the larger widths, but collection was slower.
Across all 30 cells, preparation, inference and action selection accounted
for 84.2%–95.3% of collection time. Native stepping and observation
encoding accounted for just 1.0%–2.8%.

Packing different shape buckets into separate calls was costly for Torch
on this workload. At width 64, Torch CPU needed 18.08 seconds for padded
minibatches and 177.82 seconds for bucketed minibatches at the same 349
Adam steps. Padded Torch learning was 3–12× faster across widths and
devices. MLX learning was within about 10% between layouts and led the
parity-passing bucketed arms at 23.7, 9.8 and 6.4 active decisions/s.

## What stayed comparable

For each width, the four-stream Lessons/Allies baseline ran from the same
initial checkpoint. One padded CPU float32 update supplied eight
collection calls and eight learner minibatches for parity before the live
timing. Every float32 arm passed. MPS bf16 passed at width 384 in both
layouts, but missed the loss check at width 64 and the full-gradient
check at width 256. MLX bf16 improved wide-model learner speed, but
missed the then-current 1% relative loss tolerance in every cell
(1.65%–10.03%). Those arms ran with finite values, gradients and steps.
Their timings describe approximate execution, not equivalent learning.

Live games diverged across backends, and measured arms took 279–477 Adam
steps. This is one owned mini, one capture per width and three timed
updates per cell. Differences under about 10% are hard to resolve here,
and no playing-strength comparison was made. Peak worker RSS stayed
under 3 GiB. The run took about 2.9 hours and rented no compute.

## Recommendation

Keep local baseline training padded and leave bucketing to CUDA. Revisit
MLX if its learner closes the gap on the same captured minibatches, or
MPS if collection improves enough to matter at the larger widths. A new
Apple GPU or a larger stream count warrants a fresh comparison, not a
projection from four streams on the M1.

## Evidence

The [benchmark](../mini_baseline_backends.py) can regenerate the complete
tables from the retained receipts without running self-play.

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mini_baseline_backends/w{64,256,384}l2/{padded,bucketed,machine.json,source.json,capture-files.json}
uv run python experiments/mini_baseline_backends.py report --out experiments/data/mini_baseline_backends
```
