---
requires: baseline measurements, the optimization diff, and same-machine comparisons
produces: performance verdict and open bottlenecks in `.lf/scratch/plan.md`
action_style: procedural
---
Judge measured engine speedups against unchanged behavior without editing code.

1. **Compare same-machine uninstrumented release builds** (`bench_steps`, `bench_search`), confirming matching identities and digests. On contended hosts, require retired instructions and a CPU profile rather than deferring speed to CI; matching `bench_states` counters alone never clears per-step cost. Flag superlinear `bench_states` growth on touched large-board shapes even when curated decks aren't slower.
2. **Reject semantic regressions.** Check debug invariants and affected behavior; narrower choices, lost observations, or changed digests void any speedup.
3. **Update `.lf/scratch/plan.md`** with confirmed gains, negative results, and remaining bottlenecks. On a `card-perf`-scoped branch, record pre-existing global hotspots as `engine-performance` follow-ups once branch regressions and new-card blowups are fixed.

## Loop decision
- **`iterate`:** a profile shows another credible gain or an unprofiled `bench_steps`/`bench_search` regression remains.
- **`advance`:** none remains (note what was ruled out; clearing the 10% budget floor alone does not finish optimization).
