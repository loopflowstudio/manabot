---
requires: baseline measurements, the optimization diff, and same-machine comparisons
produces: performance verdict and open bottlenecks in `.lf/scratch/plan.md`
action_style: procedural
---
Verify the optimization delivers a real, behavior-identical speedup on the same machine, then decide whether another profiled bottleneck is worth attacking. Do not edit code here.

1. **Demand honest numbers.** Compare same-machine uninstrumented release `bench_steps`/`bench_search` with matching digests (retired instructions + CPU profile on contended hosts; `bench_states` counters alone don't clear per-step cost). Flag superlinear `bench_states` growth on touched large boards even when curated decks aren't slower.
2. **Void semantic regressions.** Narrowed choices, lost observations, broken debug invariants, or changed digests invalidate any speedup.
3. **Record what held and what didn't** in `.lf/scratch/plan.md` (filing pre-existing global hotspots as `engine-performance` follow-ups on `card-perf` branches).

## Loop decision
- **`iterate`:** a profile shows another credible gain or an unprofiled regression remains.
- **`advance`:** none remains (note what was ruled out; clearing the 10% budget floor alone doesn't finish optimization).
