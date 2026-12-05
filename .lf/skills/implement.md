---
extends: builtin
---
## In this repository

Run only the narrowest focused test and linter (`ruff` or focused `cargo test`) targeting what changed, always passing `--no-sync` with `uv run` in worktrees when not rebuilding Rust. Defer `scripts/verify_plan.py run` and full suites to pre-PR checks and CI; see [verify a diff locally](../../docs/development.md#verify-a-diff-locally).

When moving dependencies between `managym` crates, also run `cargo check --locked --example bench_search --example bench_steps` from `managym/`.

For an unreleased companion-repo integration, smoke-test against the companion checkout; if reviewers need to reproduce it from the PR, pin a temporary Git source in `tool.uv.sources` + `uv.lock`, then switch back to the published package before merging.
