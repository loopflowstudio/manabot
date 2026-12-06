---
extends: builtin
---
## In this repository

- **Compress incrementally.** If the branch already has an `lf compress:` commit, scope to the diff since the latest one and follow it outward; prefix your own commit subjects with `lf compress:`.
- **Check narrowly.** Run the slice's focused checks (`CARGO_BUILD_JOBS=2` for Rust). Rebuild the Python extension only when Python checks cover the cut and Rust tests cannot.
- **Coverage handoff.** In the `coverage` graph, even a no-edit pass runs and records any missing or stale [handoff checks](../../docs/development.md#card-batch-handoff-checks).
