---
extends: builtin
---
## In this repository

- **Follow real callers and hot paths.** Trace downstream callers across processes, check hot paths for throughput, cache/memory ownership, thread safety, and statistical validity, and compare parallel APIs against `origin/main` when they moved.
- **Prove missing facts before adding policy history.** Walk two successive decisions from the viewer's seat using only existing observations to show which public fact disappears between them.
- **Finish the rule and close splits in this Task.** Apply the change's rule on every reachable surface without test workarounds, unify duplicated representations current callers can share, and keep each Comprehensive Rules concept in one type under the CR's name (a second spelling of an existing concept is a split to close here) — deferring only for another named open Task on the same type, an untouched mechanism, or a declared break (`scripts/pinned_pilot.py record`, `scripts/public_api.py record --allow-break`, or `scripts/engine_budget.py record` — a person decides; a `token_renames.rs` entry is not a break).
- **Check rules against real interactions.** Verify directed Rust tests against the cited prior art or the local scenario when no upstream engine covers it (see [card-batch](card-batch.md)).
- **Skip passes that add no concept.** Rewrite the review page only when work since the last review added a unification slice, hand-grew a variant/flag family, gave an existing flag or enum a second rules meaning, or changed a rules type, observation/token kind, `Command`, or decision shape. Otherwise report "nothing to change" in one line.
