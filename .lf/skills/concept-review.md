---
extends: builtin
---
## In this repository

Trace the operations a downstream caller needs across the process boundary.
Check hot paths for throughput, cache and memory ownership, thread safety,
statistical validity and composability. Revisit wrappers, caps and batch
layouts when their execution model changes.

Before adding history to a policy input, walk two successive decisions from
the viewer's seat using only the observations the policy already receives.
Which public choice, or detail of the board when it was made, disappears
between them? Use that example to decide what extra history to capture.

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

**Close splits the branch extends.** Compare the branch to its base. Use
`Fix here` when the diff duplicates a representation that current callers
can share. For a card batch, name the card and reachable interaction that
needs each proposed extension. Drop machinery whose only caller would be a
hypothetical card. Give other deferred findings a concrete reason:

- Another open Task is changing the same type. Name that Task.
- The diff neither adds to nor edits the mechanism.
- The fix needs a break beyond what a person approved (pilot, public API or
  engine budget). Fold related token changes covered by an approved pilot
  break into one recording. Compatible token renames need no break.

**Verify each new or reshaped shared rules mechanism.** Compare how active
and recently landed card-coverage and engine work represent the same mechanic.
Identify what the implementations can share and which rules require a distinction.
Read the mechanism's note in `## Shared mechanisms` or recover it from the
introducing slice's commit. Check its reasoning against Phase, Forge and
XMage using the [card-batch entry points](card-batch.md). Verify that the
directed Rust test exercises the cited scenario. Fill any gaps in the
finding, including where an engine has no precedent.

**The review disposition sets the next pass.** Use the repository disposition
as the built-review bar. Write every `Fix here` finding as a checkable entry
under `## Review targets`, in one 30–50 minute pass that keeps the planned
slice whole. When asked for a loop decision, `iterate` for those targets and
`advance` when they and the intended outcome hold. Put only `File Task` and
`Drop` under `## Deferred findings`, each with its reason. PR size alone never
justifies deferral.
Collapse each finished slice to one line with its commit, keeping remaining
slices, open defects with reproductions and what people said. Read the slice's
commits and recorded test results instead of rerunning checks. For a check that
needs a published release, record the version and first command to run when
it ships.

**Skip a pass that adds no concept.** Review and rewrite the page to match
`HEAD` if work since the last review added a unification slice to the plan,
grew a list, flag set or variant family by hand, or added or changed a rules
type, an observation or token kind, a Command or a decision shape. Otherwise,
in a headless run that only authored cards or moved callers onto reviewed types,
records and APIs, leave the existing review page untouched. In the plan, mark
each `## Review targets` entry met or unmet with evidence. When asked to decide,
apply the loop decision to those results and the intended outcome.
