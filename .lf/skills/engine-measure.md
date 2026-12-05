---
requires: a working engine change and the workloads that exercise it
produces: a profile-backed optimization plan in `.lf/scratch/plan.md`
action_style: procedural
---
Read `managym/AGENTS.md`, measure where the engine spends time, and plan only profile-backed speedups in `.lf/scratch/plan.md`.

1. **Benchmark base vs. candidate cleanly.** Run uninstrumented release `bench_steps` and `bench_search` (no `--features benchmark`), recording behavior digests and wall time. On a contended host, measure load-invariant retired instructions (`/usr/bin/time -l` or `perf stat`) and capture a CPU profile (`sample` or `perf`) instead of deferring speed to CI.
2. **Check touched stress states.** Run `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml` ([stress states](../../docs/development.md#stress-states)) on touched large-board shapes (add one if none fits). Never induce load or run a stress loop. Matching `bench_states` counters alone never clears per-step cost.
3. **Plan from the profile, not guesses.** For each real bottleneck, write one slice in `.lf/scratch/plan.md`: hypothesis, what it deletes, and its focused check—keeping complete choices, observation capacities, `skip_trivial`, and debug assertions intact.
4. **Stop when nothing is worth attacking.** If no credible bottleneck remains, record the numbers and plan no slices (clearing the 10% budget floor alone doesn't prove that). Leave unavailable hardware as an exact deferred command with no speed claim.
5. **Respect `card-perf` scope.** If `card-perf` already recorded a baseline in `.lf/scratch/plan.md`, reuse it and plan fixes only for branch regressions or superlinear new-card paths; file pre-existing global hotspots under `engine-performance`.
