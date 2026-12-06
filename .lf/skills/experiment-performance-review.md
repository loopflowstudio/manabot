---
requires: the comparison plan, the optimization diff and its run receipts
produces: supported gains, void comparisons and remaining work in `.lf/scratch/plan.md`, plus updated report and ledger
action_style: procedural
---
Read `experiments/AGENTS.md` and applicable `manabot/` guides first. Audit receipts directly to separate real, behavior-identical speedups from host noise or semantic drift, then update the report and ledger. Do not edit code here.

1. **Verify comparison validity from raw receipts.** Baseline and candidate must share exact host identity (GPU labels alone hide 1.6–1.8× host variation), build, model size, world, capacities, precision, and serving settings. Cross-machine wall time is never a software speedup.
2. **Compare interleaved post-warmup numbers honestly.** Check update time, stepping/encoding, inference calls & rows/call, learner time, decisions, games, and eval share (`performance.json`), keeping CUDA diagnostics separate, never summing overlapping clocks, comparing packed samples against matched solo ordinals, and keeping misses and spread visible.
3. **Void semantic drift; prove strength when behavior changes.** Missing digests, unexplained divergence, narrowed choices, lost observations, changed skipping, or broken checkpoints invalidate any speedup. When adoption trades on playing strength, require paired training seeds on held-out deals (head-to-head and vs. common heuristic, swapped seats, equal-update and equal-wall-time side by side).
4. **Close the loop.** Write the result in the report, update [the experiment ledger](../../experiments/ledger.tsv), and confirm verified wins are wired into defaults (or marked `deferred`).

**Iterate** when a profile shows a credible next bottleneck; **Advance** when none remains (noting what was ruled out, deferred hardware checks, and that one model size doesn't extrapolate across the ladder).
