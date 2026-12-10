---
extends: implement
---
## Engine performance

Read `managym/AGENTS.md` first.

- **Attack only profiled bottlenecks.** Build the next slice from `.lf/scratch/plan.md` — never rewrite cold paths on intuition. On a `card-perf` branch, fix only branch regressions or superlinear new-card paths.
- **Keep behavior identical.** Never narrow legal offers, drop observations, alter digests, disable `skip_trivial`, or relax debug assertions; run affected debug Rust tests after edits.
- **Prove the win on the same machine.** Compare uninstrumented release `bench_steps`/`bench_search` locally on the Mac (`CARGO_BUILD_JOBS=2`, `/usr/bin/time -l` retired instructions on contended hosts) plus touched `bench_states` (`--features benchmark`) with matching digests; **never rent GPUs or Etude GPU hosts for pure-CPU Rust benchmarks**. Never induce load. Revert misses or digest shifts and log the negative result in `.lf/scratch/plan.md`.
