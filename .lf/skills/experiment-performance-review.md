---
requires: the comparison plan, the optimization diff and its run receipts
produces: supported gains, void comparisons and remaining work in `.lf/scratch/plan.md`, plus updated report and ledger
action_style: procedural
---
Read `experiments/AGENTS.md` and the applicable `manabot/` guides first. Audit the throughput and strength numbers directly from receipts without editing code.

1. **Check comparison validity.** Read receipts directly, not summaries. Baseline and candidate must share exact host identity (a GPU label alone hides 1.6–1.8x host variation), build, model size, world, capacities, vocabulary, precision, and serving settings. Cross-machine wall time is never a software speedup.
2. **Compare interleaved post-warmup updates, size by size:** update time, collection stepping/encoding, inference calls and rows per call, learner time, decisions, and games. Keep CUDA counts and transfer probes separate from throughput, report evaluation's share from `performance.json`, never sum overlapping clocks or call elapsed time a bill, compare packed overlapping samples against matched solo ordinals, and keep negative results and run-to-run spread visible.
3. **Check equivalence.** Verify digests, matched traces, and affected correctness checks. Missing digests or unexplained divergence leave equivalence unproved; narrowed choices, lost observations, changed skipping, or a broken checkpoint contract void the speedup.
4. **Check playing strength when adoption turns on it.** Require paired training seeds evaluated on the same held-out deals head-to-head and against the same heuristic with swapped seats, showing equal-update and equal-wall-time side by side. Name missing checks and leave the trade-off to the reviewer; keep frozen worlds, observation versions, and recipes fixed.
5. **Record the outcome.** Write the result in the report and update [the experiment ledger](../../experiments/ledger.tsv) with the measured workload and verdict rationale. Confirm verified gains are wired into the default, or mark unpromoted wins `deferred`.

**Iterate** with the next bottleneck when a profile shows a credible gain; **Advance** when none remains (noting what was ruled out, any deferred hardware checks, and that one model size doesn't extrapolate across the ladder).
