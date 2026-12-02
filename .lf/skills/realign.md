---
extends: builtin
---
## In this repository

**The next slice comes from the plan.** Keep the planned slice whole and
batch its concept fixes, refactors, deletions and failing checks into one
30–50 minute pass. Schedule every `Fix here` finding in a planned pass.
Only `File Task` and `Drop` belong under `## Deferred findings`, each with
its review reason. PR size alone never justifies deferral. Carry checked
prior-art findings into their mechanism notes. At the final release check,
iterate for broken or missing promised behavior and advance once it passes.

**Keep the plan short.** Collapse each finished slice to one line with its
commit. Keep remaining slices, open defects with reproductions and what people
said. Preserve `## Shared mechanisms` and `## Stress shapes` through review
and `card-perf`.

**Reuse what implement ran.** Read the slice's commits and recorded test
results; don't rerun checks or reread finished slices.

Schedule independent work and integration checks that can use the upstream
checkout first. For checks that require a published release, record the
version and first command to run when it ships.
