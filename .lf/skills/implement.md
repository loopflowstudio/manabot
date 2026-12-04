---
extends: builtin
---
## In this repository

Record the starting commit before editing. Run `uv run --no-sync python scripts/verify_plan.py run --base <pass-start-commit>` for the pass (or `--base HEAD` while uncommitted) and record passing checks with elapsed time. See [verify a diff locally](../../docs/development.md#verify-a-diff-locally).

When moving dependencies between `managym` crates, also run `cargo check --locked --example bench_search --example bench_steps` from `managym/`.

For an unreleased companion-repo integration, smoke-test against the companion checkout; if reviewers need to reproduce it from the PR, pin a temporary Git source in `tool.uv.sources` + `uv.lock`, then switch back to the published package before merging.
