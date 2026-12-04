---
extends: builtin
---
## In this repository

In the Coverage Wave, use `coverage` for card batches and `code` for a
standalone rules refactor that migrates existing cards.

When asked to ship, commit, push and leave the test matrix to `deliver` and CI.
If the Task server cannot start delivery, run `lf -b graph deliver` in the checkout.

When asked to open a Task in Rex, open its primary conversation in a session
named for the Task ID. Verify the pane shows that conversation after startup.
