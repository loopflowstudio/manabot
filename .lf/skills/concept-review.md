---
extends: builtin
---
## In this repository

Check hot paths for throughput, cache and memory ownership, thread safety,
statistical validity and composability. When the execution model changes,
revisit the wrappers, caps and batch layouts it justified. Trace a downstream
caller across the process boundary to see which operations it still needs.

Model Comprehensive Rules state directly. Before splitting a format into types,
apply its rules to the same deck with and without a known pool. Pass the pool
where it constrains copies.
Prefer direct verbs over side-channel polling. For a
card move, use one verb across source zones and let callers specify the zone
when they know it. When an edit chooses among copies, walk a case where one
copy is known to the opponent or linked to a pending return. Prefer the copy
that preserves those facts. Use the public verb in the replay journal.
Compare parallel APIs with current `origin/main` and plan a sync if they moved.
When the engine and a heuristic make the same choice, share the calculation
and have the heuristic supply its inputs from the viewer's observation.

**Finish the rule on every surface it touches.** A finding that leaves the
change's own rule unapplied on a surface callers still reach, or that a test
works around (an oracle that stops early), is a slice of this Task.

**Close splits the branch extends.** Compare the branch to its base. Clarity,
simplicity and duplication findings are `Fix here` whenever the diff adds an
instance to the split or edits its owner. Give each finding one disposition.
Mark `File Task` or `Drop` only with one of these reasons on the finding:

- Another open Task is changing the same type. Name that Task.
- The diff neither adds to nor edits the mechanism.
- The fix needs a declared break (`pinned_pilot.py record`,
  `public_api.py record --allow-break` or `engine_budget.py record`).
  A person decides whether to declare it. A compatible rename entry
  (`token_renames.rs`) is not a break.

Apply this rule regardless of PR size or immediate player-visible gain.

**Cite prior art for shared rules mechanisms.** Each one the branch adds or
reshapes has one design note under `## Shared mechanisms` in the plan citing
its source in [Phase (`phase-rs/phase`)](https://github.com/phase-rs/phase),
[Forge](https://github.com/Card-Forge/forge) or
[XMage](https://github.com/magefree/mage), why it adopts or diverges, and its
directed Rust test. Verify that citation against what the cited engine actually
does and confirm the test exercises the cited scenario; consult another engine
only when a rules or scaling question stays open. When the note is missing,
first recover it from the slice commit that introduced the mechanism; if no
commit has one, inspect the closest precedent and supply a checked,
source-cited note in the finding. An unchecked placeholder is not a review.

**Skip a pass that adds no concept.** Review and rewrite the page to match
`HEAD` if work since the last review added a unification slice to the plan,
grew a list, flag set or variant family by hand, or added or changed a rules
type, an observation or token kind, a Command or a decision shape. Otherwise,
in a headless run that only authored cards or moved callers onto reviewed types,
records and APIs, report "nothing to change" in one line and leave the existing
review page untouched.
