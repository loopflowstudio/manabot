---
extends: builtin
---
## In this repository

**Compress what changed since the last compress.** On a branch that already
has an `lf compress:` commit, take the diff since the latest one and follow it
outward; earlier passes already simplified the rest. Read the whole branch
only on its first compress. Start your own commit subjects with
`lf compress:` so the next pass finds where you stopped.

**Check with the slice's filter.** Use `cargo check --manifest-path
managym/Cargo.toml -p managym-cards` while editing cards, then run the affected
test roots or focused `cargo test` filter the plan names in one
`CARGO_BUILD_JOBS=2` build (one Cargo build at a time; run engine/state targets
only when `managym/state/` or `managym/src/` changed; leave the full debug
workspace suite to CI). Rebuild the Python extension only when a Python check
is the one thing covering the cut.
