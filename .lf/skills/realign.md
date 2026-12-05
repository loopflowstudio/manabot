---
extends: builtin
---
## In this repository

- **Keep slices whole and honest.** Schedule every in-scope finding into the next slice — PR size alone never justifies deferral — and put only deferred items (with reasons) under `## Deferred findings`. At the final release check, iterate for broken or missing promised behavior and advance once it passes.
- **Keep `.lf/scratch/plan.md` short.** Collapse finished slices to one line with their commit; keep open defects with reproductions, what people said, `## Shared mechanisms`, and `## Stress shapes` through review and `card-perf`.
- **Reuse recorded checks.** Read commits and recorded test results instead of rerunning checks. Schedule independent work and upstream-checkout integration checks first; for checks waiting on a published release, record the version and first command to run when it ships.
