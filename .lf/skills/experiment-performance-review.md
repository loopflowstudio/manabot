---
requires: the comparison plan, the optimization diff and its run receipts
produces: supported gains, void comparisons and remaining work in `scratch/plan.md`, with durable results in the report and ledger
action_style: procedural
---
Read `experiments/AGENTS.md` and the applicable guides under `manabot/` before reviewing.

Review the evidence for throughput and playing strength.

1. Read the receipts directly, not a summary. Baseline and candidate must
   share `TrainingRun.host` (a GPU label alone hides 1.6–1.8x host
   variation), build, model size, world, capacities, vocabulary, precision
   and serving settings. Cross-machine wall time is never a software speedup.
2. Compare interleaved post-warmup updates, size by size: update time,
   collection's stepping and encoding, inference calls and rows per call,
   learner time, decisions and games. Keep CUDA counts and transfer probes
   separate from throughput, report evaluation's share from
   `performance.json`, and don't sum overlapping clocks or call elapsed time
   a bill. Packing requires overlapping samples against matched solo
   ordinals. Keep negative results and run-to-run spread visible.
3. Check digests, matched traces and affected correctness checks. Missing
   digests or unexplained divergence leave equivalence unproved; narrowed
   choices, lost observations, changed skipping or a broken checkpoint
   contract void the speedup.
4. When adoption turns on playing strength, look for paired training seeds.
   On the same held-out deals, compare the two arms head-to-head and each
   against the same heuristic, swapping seats. Show equal-update and
   equal-wall-time results side by side. Identify missing evidence and
   leave the trade-off to the reviewer. Keep frozen worlds, observation
   versions and recipes fixed. Don't edit code here.
5. Write the durable result in the report and update the tested lever in
   [the experiment ledger](../../experiments/ledger.tsv). Include the measured
   workload and why the result supports the current verdict. Confirm verified
   gains are wired into the applicable default. Mark measured gains still
   outside it `deferred`.

When deciding whether to continue:

- **Iterate** with the next bottleneck when a profile shows a credible gain.
- **Advance** when none remains, noting what was ruled out; one model size
  doesn't extrapolate to the ladder. Identify any deferred hardware checks.
