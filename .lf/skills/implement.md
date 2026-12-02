---
extends: builtin
---
## In this repository

When tuning a heuristic, replay losses on training deals and compare alternative
choices at recurring decisions. A trained value estimate can flag positions to
inspect. Replay through the next main phase before counting a delayed play as
missed. Verify the change on paired deals.

Record the starting commit before editing. Run `uv run --no-sync python
scripts/verify_plan.py run --base <pass-start-commit>` for the pass, or use
`--base HEAD` while the entire pass is uncommitted. Record the checks that passed
and their elapsed time. The default base checks the whole branch. The
[development setup](../../docs/development.md#verify-a-diff-locally) includes
Maturin for the runner's dev extension build.

While editing cards, use `cargo check --manifest-path managym/Cargo.toml -p
managym-cards`. Finish Rust edits before running directed card, engine or state
checks for behavior outside the plan. Run the affected card test roots together
with `CARGO_BUILD_JOBS=2`. CI runs the full suite. [Card test roots](../../managym/cards/tests/cards/README.md)

When moving dependencies between managym crates, also run `cargo check --locked
--manifest-path managym/Cargo.toml --example bench_search --example
bench_steps` to catch missing dependencies in the Engine Budget targets.
Run individual failing commands while debugging. To record a passing receipt,
rerun `scripts/verify_plan.py run` through uv with the original `--base` scope.

For an unreleased integration, run the consumer smoke against the companion
checkout. When reviewers need to reproduce it from the PR, use a temporary
Git source in `tool.uv.sources` and commit the resolved revision in `uv.lock`.
Switch to the published package and re-lock before merging.
