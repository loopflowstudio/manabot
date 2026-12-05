---
extends: builtin
---
## In this repository

- **Batch each slice whole.** Keep the next slice's concept fixes, refactors, deletions, and failing checks in one 30–50 minute pass. Schedule every in-scope finding — PR size alone never justifies deferral — and put only deferred items (each with its reason) under `## Deferred findings`. Carry checked prior-art notes into their mechanism notes. At the final release check, iterate for broken or missing promised behavior and advance once it passes.
- **Keep `.lf/scratch/plan.md` short.** Collapse each finished slice to one line with its commit; keep remaining slices, open defects with reproductions, what people said, `## Shared mechanisms`, and `## Stress shapes` through review and `card-perf`.
- **Reuse what `implement` ran.** Read commits and recorded test results instead of rerunning checks or rereading finished slices. Schedule independent work and upstream-checkout integration checks first; for checks waiting on a published release, record the version and first command to run when it ships.
