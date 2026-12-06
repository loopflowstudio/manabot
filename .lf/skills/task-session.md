---
extends: builtin
---
## In this repository

- Use `code` for behavior-preserving learner or standalone rules refactors. Use `coverage` for card batches.
- When asked to ship, commit, push, and let `deliver` and CI run the test matrix. If the Task server cannot start delivery, run `lf -b graph deliver` directly from the Task checkout.
- When asked to open a Task in Rex, open its primary conversation in a session named for the Task ID and verify the pane shows that conversation after startup.
