---
extends: builtin
---
## In this repository

Trace downstream callers across process boundaries. Check hot paths for throughput, cache/memory ownership, thread safety, statistical validity, and composability. Revisit wrappers, caps, and batch layouts when their execution model changes.

Before adding history to a policy input, walk two successive decisions from the viewer's seat using only existing observations to prove which public fact disappears between them.

Compare parallel APIs with current `origin/main` and plan a sync if they moved.

For card and rules changes, verify the directed Rust tests against the cited prior art, including interactions with no upstream precedent (see [card-batch](card-batch.md)).

**Finish the rule on every surface it touches.** Any finding that leaves the change's own rule unapplied on a reachable surface, or worked around by a test, belongs in this Task.

**Close splits the branch extends.** Use `Fix here` when the diff duplicates a representation current callers can share. Defer only with a concrete reason:
- Another named open Task is changing the same type.
- The diff neither adds to nor edits the mechanism.
- The fix needs a declared break (pilot, public API, or engine budget) beyond what a person approved. Fold token changes covered by an approved pilot break into one recording. Compatible token renames need no break.

**Plan the next pass.** Put each `Fix here` outcome under `## Review targets` and batch the fixes with the planned slice in one 30–50 minute pass. Only `File Task` and `Drop` go under `## Deferred findings`, each with a reason. PR size alone never justifies deferral. Reduce finished slices to one line with their commit. Keep remaining slices, open reproductions, and decisions. Reuse recorded tests and name the release and first command for checks that must wait for publication.

**Skip a pass that adds no concept.** Rewrite the review page only when work since the last review added a unification slice, grew a list/flag/variant family by hand, or changed a rules type, observation/token kind, `Command`, or decision shape. Otherwise leave the page untouched. Mark review targets met or unmet with evidence in the plan and use those results to decide whether to iterate or advance.
