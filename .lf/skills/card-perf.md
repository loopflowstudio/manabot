---
requires: a reviewed card batch and `## Stress shapes` in `.lf/scratch/plan.md`
produces: branch-scoped performance numbers in `.lf/scratch/plan.md` and routing JSON (`clean` or `optimize`)
action_style: procedural
---
Check whether this branch's new cards or diff regressed engine speed, then route to `clean` or `optimize`. Leave profiling and fixes to `engine-measure` (do not edit engine code here; adding a missing `bench_states` recipe is fine).

1. **Test new-card stress shapes.** Run `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml` ([stress states](../../docs/development.md#stress-states)) on every board under `## Stress shapes` in `.lf/scratch/plan.md` (recover missing entries from slice commits or add a compact recipe). Compare `calls`, `states`, or retired instructions (`/usr/bin/time -l`) across sizes like `4,8,16` for superlinear growth. Never induce load or run a stress loop.
2. **Check no-regression vs. branch base.** Run uninstrumented release `bench_steps` and `bench_search` (no `--features benchmark`) on base and candidate on the same machine with matching behavior digests. On a contended host, compare retired instructions (`/usr/bin/time -l` or `perf stat`) rather than wall time.
3. **Record numbers and scope in `.lf/scratch/plan.md`.** If routing `optimize`, name only the regressed benchmark or superlinear new-card shape; send pre-existing global hotspots to separate `engine-performance` Tasks.

Return `{"path":"optimize"}` if retired instructions regressed >~2% on `bench_steps`/`bench_search` or a new card scales superlinearly; otherwise return `{"path":"clean"}`.
