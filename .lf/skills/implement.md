---
extends: builtin
---
## In this repository

When tuning a heuristic, replay losses on training deals and compare alternative
choices at recurring decisions. A trained value estimate can flag positions to
inspect. Replay through the next main phase before counting a delayed play as
missed. Verify the change on paired deals.

While editing cards, use `cargo check --manifest-path managym/Cargo.toml -p
managym-cards`. Finish Rust edits before running the affected card test roots
together with `CARGO_BUILD_JOBS=2`. Add directed engine or state tests when
their code changes. CI runs the full suite. [Card test roots](../../managym/cards/tests/cards/README.md)

When moving dependencies between managym crates, also run `cargo check --locked
--manifest-path managym/Cargo.toml --example bench_search --example
bench_steps` to catch missing dependencies in the Engine Budget targets.
Rebuild the extension once if a Python check needs it. Retry only failed
checks.

For an unreleased integration, run the consumer smoke against the companion
checkout. When reviewers need to reproduce it from the PR, use a temporary
Git source in `tool.uv.sources` and commit the resolved revision in `uv.lock`.
Switch to the published package and re-lock before merging.
