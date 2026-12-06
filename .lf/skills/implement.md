---
extends: builtin
---
## In this repository

Record the starting commit before editing. Run `uv run --no-sync python scripts/verify_plan.py run --base <pass-start-commit>` for the pass (or `--base HEAD` while uncommitted) and record passing checks with elapsed time. See [verify a diff locally](../../docs/development.md#verify-a-diff-locally).

When review depends on an offline probe, run it on the intended checkpoint at the requested scale or reuse an accepted run. Give the sample size and the choices it distinguishes.

When moving dependencies between `managym` crates, also run `cargo check --locked --example bench_search --example bench_steps` from `managym/`.

For an unreleased companion-repo integration, smoke-test against the companion checkout; if reviewers need to reproduce it from the PR, pin a temporary Git source in `tool.uv.sources` + `uv.lock`, then switch back to the published package before merging.
