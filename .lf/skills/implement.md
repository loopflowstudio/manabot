---
extends: builtin
---
## In this repository

When tuning a heuristic, replay losses on training deals and compare alternative
choices at recurring decisions. A trained value estimate can flag positions to
inspect. Replay through the next main phase before counting a delayed play as
missed. Verify the change on paired deals.

When review depends on an offline probe, run it on the intended checkpoint at
the requested scale, or reuse a completed run accepted for that review. Give
the sample size and explain which choices the results distinguish, if any.

Record the starting commit and run `uv run --no-sync python scripts/verify_plan.py
run --base <pass-start-commit>` (use `--base HEAD` for a wholly uncommitted pass).
Record passing checks and elapsed time. [Verifier setup](../../docs/development.md#verify-a-diff-locally)

While editing cards, run `cargo check -p managym-cards` from `managym/`.
Finish Rust edits before running directed card, engine or state
checks for behavior outside the plan. Run the affected card test roots together
with `CARGO_BUILD_JOBS=2`. CI runs the full suite. [Card test roots](../../managym/cards/tests/cards/README.md)

When moving dependencies between managym crates, also run `cargo check --locked
--example bench_search --example bench_steps` from `managym/` to check the
Engine Budget targets.
Run individual failing commands while debugging. To record a passing receipt,
rerun `scripts/verify_plan.py run` through uv with the original `--base` scope.

For an unreleased integration, run the consumer smoke against the companion
checkout. When reviewers need to reproduce it from the PR, use a temporary
Git source in `tool.uv.sources` and commit the resolved revision in `uv.lock`.
Switch to the published package and re-lock before merging.
