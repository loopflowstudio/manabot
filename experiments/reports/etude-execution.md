# What adopting Etude changed in self-play

**On a RunPod RTX A6000, the Etude branch ran at 954 learner decisions/s
against 945 on main.** The two repeats disagreed on which was faster.
Managed CUDA inference batched up to 14 rows, and a resumed baseline
reached the same score on the same 128 evaluation legs despite doing
different training work. This is evidence about execution, not a
playing-strength result.

## Elemental on one GPU

Both trees used the same resolved Elemental settings, unchanged engine,
and seed 197, with 256 streams and a float32 width-64 policy. Four
alternating three-update arms measured direct execution. Queued launch
and delivery were outside the comparison.

| Arm | Learner decisions | Games | Optimizer steps | Collection s | Learning s | CLI wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Etude branch 1 | 152,546 | 775 | 597 | 92.71 | 64.13 | 166 |
| Main 1 | 154,506 | 774 | 605 | 101.16 | 66.22 | 179 |
| Etude branch 2 | 152,874 | 774 | 599 | 98.73 | 64.46 | 169 |
| Main 2 | 152,139 | 774 | 595 | 92.67 | 64.49 | 163 |

The branch's roughly 1% pooled active-rate advantage is smaller than the
variation across repeats. Six updates took 335 seconds of CLI wall time
on the branch and 342 on main.

## Durable writes depend on the host

On the A6000, the branch did not touch SQLite and recorded immutable
checkpoint files already inside the output directory by reference. Its
final learner-state saves took 50.59 and 103.01 ms, and its longest
observed sync syscall took 123.708 ms on an outcome table. The first
run-declaration syncs took 3.980 and 0.745 ms. The timed arms began after
the writeback backlog had drained.

A Vast 4090 attempt had already spent more than six minutes around a
run-declaration `fsync`, with about 18 CPU seconds and 0% GPU activity.
The A6000 did not reproduce it. The Vast host's disk limit was not
measured, so the stall identifies a place to investigate, not a confirmed
throttling mechanism.

## Resume is continuation, not deterministic replay

The baseline stopped after update three, then resumed toward update six
with the saved optimizer and counters but fresh games and RNG streams.
Both arms had 2,862 learner decisions and 377 Adam steps at update three.
The uninterrupted endpoint reached 5,685 decisions and 739 steps. The
resumed one reached 5,070 and 649. Their EMA checkpoint bytes differed.

| Six-update endpoint | Deals | Wins / legs | Wall s | CUDA inputs | Mean / max batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uninterrupted | 16 | 11 / 128 | 86.19 | 6,587 | 2.99 / 14 |
| Resumed | 16 | 11 / 128 | 85.99 | 6,587 | 2.98 / 13 |

All 256 games terminated and passed replay and row integrity checks.
The endpoints agreed on every paired leg's score. One short seed and
one held-out cohort cannot distinguish strength equivalence from a
coincidental match in outcomes.

The baseline also exposed a live-token CUDA backward edge case. A
five-token batch of sequences of length two and three reproduced the
failure when the kernel was told it had 58 slots. Bounding the maximum
sequence length by the packed length fixed the failure and passed the
CUDA gradient regression on the A6000.

## Recommendation

Keep Etude execution and managed batching. Revisit overhead with
repeatable storage conditions if declaration or save latency returns,
and test the queued path and actual native worker failures separately.
Use a larger paired panel if resume behavior becomes a strength question.

## Evidence

The [harness](../etude_execution.py) and
`experiments/data/etude-execution/a6000-results.tar.gz` retain write traces,
checkpoints, timing and arena receipts. The total launcher estimate
across attempts was about $0.62.
