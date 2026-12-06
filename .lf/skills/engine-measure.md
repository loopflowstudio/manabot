---
requires: a working engine change and the workloads that exercise it
produces: a profile-backed optimization plan in `.lf/scratch/plan.md`
action_style: procedural
---
Read `managym/AGENTS.md`, find where the engine actually spends time on uninstrumented release builds, and plan only profile-backed speedups in `.lf/scratch/plan.md`.

1. **Measure base vs. candidate honestly.** Run uninstrumented release `bench_steps` and `bench_search` (no `--features benchmark`) with digests; on contended hosts use retired instructions (`/usr/bin/time -l` or `perf stat`) plus a CPU profile (`sample` or `perf`) rather than deferring speed to CI. Check touched large-board scaling with `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml` ([stress states](../../docs/development.md#stress-states)). Never induce load.
2. **Plan from profiles, or stop.** Write one slice per real bottleneck (hypothesis, deletions, focused check — never trading away complete offers, observations, `skip_trivial`, or debug asserts). Plan no slices if no real win shows up; the 10% budget floor alone doesn't prove nothing remains.
3. **Respect `card-perf` scope.** On a `card-perf` branch, reuse its baseline and fix only branch regressions or superlinear new-card paths; file pre-existing global hotspots under `engine-performance`.
