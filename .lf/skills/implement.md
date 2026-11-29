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

For an unreleased integration, build and test against the companion checkout
in the Task's environment. Update dependency pins and the lockfile at release.
If work still needs that release, record the artifact and first command in the plan.
