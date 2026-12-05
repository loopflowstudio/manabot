---
extends: implement
---
## Card coverage

Read `managym/AGENTS.md` and `managym/cards/AGENTS.md` before planning.

**Build one planned slice per session.** Complete the next 30–50 minute
cohort slice or the batched review fixes. Return `iterate` if slices remain.
For work on a coverage target, check the planned cohort against
`uv run python scripts/cards/coverage.py report --set <list> --missing`,
which prints the full card judgment. Use the reported Oracle ID when editing
or removing the row in `.lf/wave/coverage/review.jsonl`.
Build faithful cards and leave each touched rules owner clearer and simpler.
Engine elegance and performance are goals of every slice. Claim a speedup
only after measuring it.

**Compose orthogonal, CR-faithful primitives.** Reshape cramped types before
adding multi-axis variants, and model rules state directly. When a new card
reuses an effect helper, check that its verb describes the action for every
caller. If it only fits the original use, rename it across callers in this slice.
When the slice adds to a split vocabulary or edits a cramped owner, unify it
in this slice or plan a unification slice.
Keep offers complete under `skip_trivial`, preserve replay/forks and viewer
privacy, append (never reorder) v11 observation columns, leave frozen v9/v10
inputs untouched, and retire removed enum/record tokens in
`managym/src/cards/token_renames.rs` so `tests/model/test_pinned_pilot.py`
stays at zero drift.

**Test each changed shared mechanism.** Recreate the design note's cited
interaction with managym's Rust fixtures and assert the expected rules outcome.

**Finish the slice in `scratch/plan.md`.** Follow [card-batch](card-batch.md)
for mechanisms or workloads discovered during implementation. Add each new
design note under `## Shared mechanisms` and each new board that grows
expensive under `## Stress shapes`. Link an affected mechanism to its shape.
Collapse the finished slice to one line with its commit. Keep both sections
intact through review and `card-perf`.

**Close review obligations when the tests cover them.** Run the slice's
directed interaction tests alongside the affected card roots. Once a card is
admitted and its obligation has a directed test, remove its Oracle ID row from
`.lf/wave/coverage/review.jsonl`. Keep just `oracle_id` and `defects` when the
card has an open bug Task. Record cards waiting on another Task's authority in
the plan with the dependency. The coverage report derives build and test status
from the catalog and tests. Defer `scripts/refresh_academy_fixtures.py` and
`scratch/tour.yaml` updates until the final build slice or review-fix pass.

**Run the [handoff checks](../../docs/development.md#card-batch-handoff-checks)
on the final build slice or review-fix pass.**
If the release extension was already built from the current native sources and
imports in this checkout, resume at the fixture refresh. Record the results
and tested commit in `scratch/plan.md`.
