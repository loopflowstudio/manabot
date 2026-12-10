# Packing TLA self-play on RunPod and Modal

**Use a shared RunPod RTX PRO 6000 for turnaround or an L40S for the lowest
cost per game.** At eight slots the PRO 6000 delivered 118,773 games/hour.
At six slots the L40S delivered 53,936 games/hour, but returned 49,483
games per dollar against the PRO 6000's 44,154. Packing independent seeds
made much better use of a GPU than widening a single run.

## What we compared

The benchmark used the standing `tla-v3` recipe on the TLA trophy corpus:
`w384l8`, CUDA bf16, bucketed shapes, live-token attention, 256 streams and
256-row learner minibatches. Each slot ran its own seed. Workers warmed up
once, then timed updates 2–4 while all sibling slots remained active.
Worker and thread counts followed the container's CPU quota to avoid
oversubscribing packed pods.

## Where to run the next batch

| Provider and GPU | Slots | Rate | Games/hour | Games/$ | Seconds/update per seed | GPU utilization | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| RunPod L40S | 4 | $1.09/h | 51,283 | 47,049 | 72.8 | 85% | 29.5 / 44.4 GiB |
| RunPod L40S | 6 | $1.09/h | 53,936 | 49,483 | 103.3 | 95% | 43.0 / 44.4 GiB |
| RunPod RTX PRO 6000 | 6 | $2.69/h | 114,454 | 42,548 | 48.5 | 96% | 43.4 / 95.0 GiB |
| RunPod RTX PRO 6000 | 8 | $2.69/h | 118,773 | 44,154 | 62.4 | 97% | 58.3 / 95.0 GiB |
| RunPod L4 | 3 | $0.69/h | 23,889 | 34,622 | 116.3 | 95% | 20.2 / 22.0 GiB |
| RunPod A100-80GB PCIe | 8 | $2.09/h | 60,174 | 28,791 | 123.4 | 96% | 56.4 / 79.3 GiB |
| Modal L40S (8 cores / 48 GiB) | 6 | ~$2.75/h | 67,440 | 24,524 | 101.8 | 95% | 43.0 / 44.4 GiB |
| Modal RTX PRO 6000 (16 cores / 128 GiB) | 8 | ~$4.80/h | 104,883 | 21,851 | 71.1 | 91% | 60.6 / 95.0 GiB |

The six-slot Modal L40S result came with an RSS spike to 18.1 GiB per slot
and more variable slot timings. The cleaner 16-core L40S run reached
63,629 games/hour at 87.3 s/update and 6.24 GiB RSS per slot. RunPod prices
are observed all-in rates. Modal figures include separately billed CPU and
RAM at the container sizes tested. Modal's cached image did start six GPUs
in parallel in seconds, which can matter more than games per dollar for
short probes.

## Why packing wins

A solo L40S spent 51.0 of its 64.7 seconds per update collecting, with
just 20% GPU utilization. Small policy batches, host stepping and input
preparation leave gaps that other seeds can fill. Four slots raised
aggregate throughput from 14,311 to 51,283 games/hour. At six slots the GPU
was busy 95% of the time and learner contention took each seed to 103.3
s/update. Four slots leave more memory and give each seed a faster clock.

VRAM sets the L4 ceiling: the fourth slot ran out of memory. On the PRO
6000, utilization set the ceiling first. Ten slots used 74.1 of 95.0 GiB
but managed 117,274 games/hour, slightly below eight slots. At these prices
the PRO 6000 also beat the A100 PCIe by 54% in games per dollar.

## What changing one run buys

On the Modal L40S, widening from 256 streams and a 256-row minibatch to
512 streams and a 512-row minibatch moved throughput from 23,390 to
29,823 games/hour (+27%), with GPU utilization rising from 29% to 37%.
At 256 streams, increasing just the minibatch cut learner time from 10.6
to 8.0 seconds but increased peak VRAM from 6.1 to 10.1 GiB. Even the wider
solo arm did less than half the work of the clean six-slot run.

Completed scaling arms recorded no rejected steps or nonfinite values.
The maximum selected-action behavior log-ratio was at most 0.00324.
That is a numerical health check, not a strength comparison. Wider streams
also exposed a real workload risk: the original scaling seed hit a long
complete-game tail on every GPU, and the replacement seed avoided it.

## Recommendation

Keep `rp-pro6000-s8` at six to eight slots for shared training and
`rp-l40s-s6` at four to six slots when cost matters most. Use Modal for
burst capacity. Recheck the slot counts when model memory, host CPU
allocation or rental prices change. Before widening the standing recipe
for single-seed speed, check complete-game tails across seeds and measure
learning at equal time.

Timing harness: [packing benchmark](../gpu_packing_bench.py) and
[Modal launcher](../../scripts/modal_gpu_bench.py). The four RunPod pods
cost $4.40 in total.
