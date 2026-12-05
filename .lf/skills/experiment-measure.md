---
requires: a training or evaluation speed question and its workloads
produces: a measured bottleneck and comparison plan in `.lf/scratch/plan.md`
action_style: procedural
---
Read `experiments/AGENTS.md`, the applicable `manabot/` guides, [the experiment ledger](../../experiments/ledger.tsv), [training and evaluation performance](../../docs/workflows.md#training-and-evaluation-performance), `experiments/reports/training-update-time.md`, and the relevant run receipts first. Measure where training and evaluation spend time, then plan only a software speedup backed by numbers.

1. **Fix the comparison on one host.** Stay on this Task's workload and model sizes; keep frozen worlds, observation versions, and recipes fixed; never induce load. Lock exact host identity (not just the GPU label), revisions, build, device, model size, precision, input capacities, vocabulary, recipe or checkpoint, seeds, warmup, included updates, and repetitions. Use the fastest measured incumbent for backend comparisons and interleave runs to expose host drift. State whether the goal is single-seed progress or aggregate throughput; for packed runs measure both from overlapping post-warmup samples and matched solo ordinals.
2. **Read the right clocks.** Inspect the **Update time** Perf series and per-update rows, separating collection (stepping, encoding, preparation, inference, recording, assembly) from learner work, alongside inference calls and rows per call. Nested clocks don't add; across a recovery read per-update rows, not the last attempt's timers. Check idle stream steps before blaming small batches on serving.
3. **Use the maintained tools:**
   - Training: `scripts/bench_training_update.py` with `--recipe`, `--seed`, `--device`, and separate `--json` paths (or the size-ladder command documented in `docs/workflows.md`). Stop on a capacity failure; don't shrink the workload.
   - CUDA diagnostics: `--device cuda --cuda-counts PATH` (whole-run counts, not per phase or throughput).
   - Evaluation: `experiments/eval_throughput.py` and the replay-checked path ([evaluation performance](../../docs/evaluation.md#performance-evidence)), keeping `performance.json`.
4. **Keep behavior digests beside timings:** raw and EMA weights, optimizer state, and sampled games for deterministic training; matched decisions for evaluation; declared tolerances for nondeterminism. Precision, policy-lag, or batch-composition changes need separate learning runs outside this workflow.
5. **Write the plan to `.lf/scratch/plan.md`:** bottleneck, slices, **Delete — do not maintain** list, focused checks, exact commands, receipt paths, and limits beside each claim. Plan no slices if no real win shows up. If the required host is busy, use a Task-authorized rental within its cap and release it after measurement; otherwise leave the exact command as a deferred check.
