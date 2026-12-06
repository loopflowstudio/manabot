---
requires: a training or evaluation speed question and its workloads
produces: a measured bottleneck and comparison plan in `scratch/plan.md`
action_style: procedural
---
Read `experiments/AGENTS.md` and the applicable guides under `manabot/` before planning.

Measure where training and evaluation spend time, then plan only a software speedup backed by numbers.

Check the [experiment ledger](../../experiments/ledger.tsv) for earlier trials
on this workload and read their reports. The next measurement should add
knowledge to the report and ledger and help move the standing recipe forward
by integrating verified gains into the workload's default.

1. Read [training and evaluation performance](../../docs/workflows.md#training-and-evaluation-performance),
   `experiments/reports/training-update-time.md` and the relevant run
   receipts first. Separate observations from suspected causes. Stay on this
   Task's workload, model sizes, and run length. For standing CUDA runs, choose by games per dollar and consider L40S and G4. Keep frozen worlds, observation versions
   and recipes fixed. Never induce load.
2. Fix the comparison on one machine before running: exact host identity (not
   just the GPU label), revisions, build, device, model size, precision,
   input capacities, vocabulary, recipe or checkpoint, seeds, warmup,
   included updates and repetitions. For backend comparisons, use the fastest
   measured incumbent configuration for that workload. Interleave runs to
   expose host drift. When startup differs, measure cold start and warm update time, then estimate break-even and total time at the planned run length. State whether the goal is one seed's progress or
   aggregate throughput; for packed runs measure both from overlapping
   post-warmup samples and matched solo ordinals.
3. Read the **Update time** Perf series and per-update rows. Split collection
   (stepping, encoding, preparation, inference, recording, assembly) from
   learner work, alongside inference calls and rows per call. Nested clocks
   don't add; across a recovery read per-update rows, not the last attempt's
   timers. Check idle stream steps before blaming small batches
   on serving.
4. Use the maintained tools:
   - Training: `scripts/bench_training_update.py` with `--recipe`, `--seed`,
     `--device` and separate `--json` paths (or the size-ladder command once
     documented in `docs/workflows.md`). Stop on a capacity failure; don't
     shrink the workload.
   - CUDA diagnostics: `--device cuda --cuda-counts PATH` (whole-run counts,
     not per phase); diagnostics do not measure throughput.
   - Evaluation: `experiments/eval_throughput.py` and the replay-checked
     performance evidence path ([evaluation performance](../../docs/evaluation.md#performance-evidence)),
     keeping `performance.json`.
5. Keep behavior digests beside timings: raw and EMA weights, optimizer state
   and sampled games for deterministic training; matched decisions for
   evaluation; declared tolerances for nondeterminism and rounding. Check fused-kernel outputs and gradients on identical inputs at training precision. Precision, policy-lag
   or batch-composition changes need separate learning runs outside this
   workflow.
6. Write the bottleneck, slices, **Delete — do not maintain** list, focused
   checks and exact commands into `scratch/plan.md`, with receipt paths and
   limits beside each claim. Plan no slices if no real win is supported.
   If the required host is busy, use a Task-authorized rental within its
   cap and release it after measurement. If no authorized host is available,
   leave the exact command as a deferred check.
