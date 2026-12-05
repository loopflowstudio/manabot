---
requires: a reviewed card batch and `## Stress shapes` in `.lf/scratch/plan.md`
produces: branch-scoped performance numbers in `.lf/scratch/plan.md` and routing JSON (`clean` or `optimize`)
action_style: procedural
---
Verify this branch didn't slow the engine down or introduce a superlinear card board, then route `clean` or `optimize`. Don't edit engine code here (adding a missing `bench_states` recipe is fine).

1. **Catch superlinear new-card boards.** Run `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml` ([stress states](../../docs/development.md#stress-states)) across sizes like `4,8,16` on every board under `## Stress shapes` in `.lf/scratch/plan.md`.
2. **Check no-regression against branch base.** Compare uninstrumented release `bench_steps` and `bench_search` (no `--features benchmark`) on the same machine with matching behavior digests. Use retired instructions (`/usr/bin/time -l` or `perf stat`) on contended hosts; never induce load.
3. **Scope the handoff cleanly.** Record numbers in `.lf/scratch/plan.md`. Return `{"path":"optimize"}` only for >~2% retired-instruction regressions or superlinear new-card boards (file pre-existing global hotspots under `engine-performance`); otherwise return `{"path":"clean"}`.
