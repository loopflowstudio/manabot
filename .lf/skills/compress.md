---
extends: builtin
---
## In this repository

**Compress what changed since the last compress.** On a branch that already
has an `lf compress:` commit, take the diff since the latest one and follow it
outward; earlier passes already simplified the rest. Read the whole branch
only on its first compress. Start your own commit subjects with
`lf compress:` so the next pass finds where you stopped.

**Check with the slice's filter.** While editing cards, use `cargo check
--manifest-path managym/Cargo.toml -p managym-cards`. Run the plan's
focused tests in one `CARGO_BUILD_JOBS=2` build. Add directed engine or
state tests when their code changes. CI runs the full suite.
[Card test roots](../../managym/cards/tests/cards/README.md)

Rebuild the Python extension only when a Python check covers the cut and
the Rust tests cannot.

In the `coverage` graph, even a pass without edits must run and record any
missing or stale [handoff checks](../../docs/development.md#card-batch-handoff-checks).
