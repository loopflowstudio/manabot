---
requires: a reviewed card batch and `## Stress shapes` in `.lf/scratch/plan.md`
produces: branch-scoped performance numbers in `.lf/scratch/plan.md` and routing JSON (`clean` or `optimize`)
action_style: procedural
---
Verify this branch didn't leave avoidable cost on the table or introduce a superlinear card board, then route `clean` or `optimize`. Don't edit engine code here (adding a missing `bench_states` recipe is fine).

1. **Catch superlinear new-card boards.** Run `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml` ([stress states](../../docs/development.md#stress-states)) across sizes like `4,8,16` on every board under `## Stress shapes` in `.lf/scratch/plan.md`.
2. **Check non-mechanic boards against branch base.** Compare uninstrumented release `bench_steps` and `bench_search` (no `--features benchmark`) locally on the Mac (`CARGO_BUILD_JOBS=2`) with matching behavior digests; use retired instructions (`/usr/bin/time -l`) on contended hosts, rely on CI `Engine Budget` for paired Linux timing, and **never rent GPUs or Etude GPU hosts for card coverage or CPU Rust benchmarks**. Never induce load.
3. **Judge with wisdom, not a threshold.** Record numbers in `.lf/scratch/plan.md` and ask two questions: (a) are boards that don't play this batch's mechanics paying for them (hooks, scans, or layer rebuilds that should short-circuit when absent)? (b) does a new-card board scale superlinearly or leave easy headroom on code this branch added? Return `{"path":"optimize"}` whenever either is true — regardless of whether a fixed percentage tripped — and scope `engine-measure` to the branch's overhead (file pre-existing global hotspots under `engine-performance`). Otherwise return `{"path":"clean"}`.
