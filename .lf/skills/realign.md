---
extends: builtin
---
## In this repository

**The next slice comes from the plan.** Keep the planned slice whole and
batch its concept fixes, refactors, deletions and failing checks into one
30–50 minute pass. Schedule every `Fix here` finding in a planned pass.
Put `File Task` and `Drop` findings and their reasons under
`## Deferred findings`; defer nothing else, PR size included. Carry checked prior-art
notes from the review into the plan. At the final release check, iterate
for broken or missing promised behavior and advance once the check passes.

**Keep the plan short.** Every later step reads all of `scratch/plan.md`.
Collapse a finished slice to one line with its commit; its detail is in git.
Keep remaining slices, open defects with their reproductions, what people
said, `## Shared mechanisms` and `## Stress shapes` until review and
`card-perf` have used their design notes, workloads and shapes.

**Reuse what implement ran.** Read the slice's commits and recorded test
results; don't rerun checks or reread finished slices.

Schedule independent work and integration checks that can use the upstream
checkout first. For checks that require a published release, record the
version and first command to run when it ships.
