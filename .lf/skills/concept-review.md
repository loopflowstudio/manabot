---
extends: builtin
---
## In this repository

- **Trace real callers and hot paths.** Follow downstream callers across processes, check hot paths for throughput, cache/memory ownership, thread safety, statistical validity, and composability, and revisit wrappers, caps, and batch layouts when their execution model changes. Compare parallel APIs against `origin/main` and plan a sync if they moved.
- **Prove missing facts before adding policy history.** Before adding history to a policy input, walk two successive decisions from the viewer's seat using only existing observations to show which public fact disappears between them.
- **Finish the rule and close splits in this Task.** Apply the change's rule on every reachable surface without test workarounds, and unify duplicated representations current callers can share. Defer only when:
  - another named open Task is changing the same type,
  - the diff neither adds to nor edits the mechanism, or
  - the fix needs a declared break (`scripts/pinned_pilot.py record`, `scripts/public_api.py record --allow-break`, or `scripts/engine_budget.py record` — a person decides; a `token_renames.rs` entry is not a break).
- **Skip passes that add no concept.** Rewrite the review page only when work since the last review added a unification slice, grew a list/flag/variant family by hand, or changed a rules type, observation/token kind, `Command`, or decision shape. Otherwise report "nothing to change" in one line and leave the page untouched.
