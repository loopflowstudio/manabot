---
requires: a working engine change and the workloads that exercise it
produces: a profile-backed optimization plan in `.lf/scratch/plan.md`
action_style: procedural
---
Read `managym/AGENTS.md`, find where the engine actually spends time on uninstrumented release builds, and plan only profile-backed speedups in `.lf/scratch/plan.md`.

1. **Measure base vs. candidate honestly.** Run uninstrumented release `bench_steps` and `bench_search` (no `--features benchmark`) locally on the Mac (`CARGO_BUILD_JOBS=2`) with digests; on contended hosts use retired instructions (`/usr/bin/time -l`) plus a CPU profile (`sample`) rather than deferring speed to CI, and **never rent GPUs or Etude GPU hosts for pure-CPU `managym` engine benchmarks**. Check touched large-board scaling with `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml` ([stress states](../../docs/development.md#stress-states)). Never induce load.
2. **Plan from profiles, or stop.** Look first for work boards don't need (mechanics doing work when absent, redundant layer rebuilds or allocations) and easy headroom where a small change cuts real profile cost. Write one slice per worthwhile bottleneck (hypothesis, deletions, focused check — never trading away complete offers, observations, `skip_trivial`, or debug asserts). Plan no slices if no worthwhile win shows up; staying under CI's budget floor is a safety net, not evidence that nothing easy remains.
3. **Respect `card-perf` scope.** On a `card-perf` branch, reuse its baseline and fix only branch regressions or superlinear new-card paths; file pre-existing global hotspots under `engine-performance`.
