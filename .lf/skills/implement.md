---
extends: builtin
---
## In this repository

**Read the slice, not the history.** Read the plan's next slice and the files
it names. Finished slices are one line each and their detail is in git.

**Build native code once per pass.** Finish Rust edits before running the
slice's focused `cargo test` filter. Rebuild the Python extension only when a
named Python check reads changed native state, and only once. After a failure,
rerun what failed, not the whole list.

For an unreleased integration, run the consumer smoke against the companion
checkout. When reviewers need to reproduce it from the PR, use a temporary
Git source in `tool.uv.sources` and commit the resolved revision in `uv.lock`.
Switch to the published package and re-lock before merging.
