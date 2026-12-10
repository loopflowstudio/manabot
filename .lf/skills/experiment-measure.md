---
requires: a training or evaluation speed question and its workloads
produces: a measured bottleneck and comparison plan in `.lf/scratch/plan.md`
action_style: procedural
---
Read `experiments/AGENTS.md`, applicable `manabot/` guides, [ledger.tsv](../../experiments/ledger.tsv), [training and evaluation performance](../../docs/workflows.md#training-and-evaluation-performance), and `experiments/reports/training-update-time.md` first. Measure where training or evaluation actually spends time on one controlled host, then plan only behavior-identical speedups backed by numbers in `.lf/scratch/plan.md`.

1. **Control the host and workload.** Lock exact host identity (not just GPU label), revisions, model size, precision, capacities, vocabulary, recipe/checkpoint, and seeds on one machine; keep frozen worlds and recipes fixed and never induce load. Interleave runs against the fastest measured incumbent; for packed runs compare overlapping post-warmup samples against matched solo ordinals.
2. **Separate collection from learner work.** Read **Update time** per-update rows (not nested timers or last-attempt recovery clocks): stepping, encoding, preparation, inference calls & rows/call, recording, assembly, and learner time. Check idle stream steps before blaming serving.
3. **Use maintained benchmarks with behavior digests:**
   - Training: `scripts/bench_training_update.py --recipe ... --seed ... --device ... --json ...` (stop on capacity failure instead of shrinking; `--device cuda --cuda-counts PATH` is diagnostic-only, not throughput).
   - Evaluation: `experiments/eval_throughput.py` and [evaluation performance](../../docs/evaluation.md#performance-evidence), keeping `performance.json`.
   - Keep digests beside timings (raw/EMA weights, optimizer state, sampled games or matched eval decisions). Precision, policy-lag, or batch-composition changes need separate learning runs.
4. **Plan only real wins.** Write bottleneck, slices, **Delete — do not maintain**, exact commands, receipt paths, and limits into `.lf/scratch/plan.md` (plan no slices if no real win shows up; rent only within Task cap and release after, or leave an exact deferred command).
