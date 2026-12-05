---
extends: implement
---
## Engine performance

Read `managym/AGENTS.md` first.

- **Build only profile-backed slices.** Take the next bottleneck from `.lf/scratch/plan.md`—never rewrite cold paths on intuition. On a `card-perf`-scoped card branch, fix only branch regressions or superlinear new-card `bench_states` paths; file pre-existing global hotspots under `engine-performance`.
- **Keep behavior identical.** Never narrow legal offers, drop observations, alter replay digests, disable `skip_trivial`, or relax debug assertions for speed. Run affected debug Rust tests (including layer/payment oracles and `bench_states` self-tests) after edits.
- **Measure on the uninstrumented release build CI times.** Compare base and candidate (`bench_steps`, `bench_search` without `--features benchmark`) on the same machine, confirming identical digests and lower retired instructions (`/usr/bin/time -l` or `perf stat`) on contended hosts, plus touched `bench_states` (`--features benchmark`) scaling and witness digests. Never induce load or run a stress loop. Revert misses or digest changes and note the negative result in `.lf/scratch/plan.md`.
