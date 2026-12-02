---
extends: implement
---
## Card coverage

**Build one planned slice per session.** Complete the next 30–50 minute
cohort slice or the batched review fixes. Return `iterate` if slices remain.
Treat engine clarity, simplicity, elegance and performance as goals alongside
faithful card behavior: leave each owner you touch cleaner, simpler and faster
than you found it.

**Compose orthogonal, CR-faithful primitives.** Reshape cramped types before
adding multi-axis variants, and model rules state directly. When a new card
reuses an effect helper, check that its verb describes the action for every
caller. If it only fits the original use, rename it across callers in this slice.
When the slice adds to a split vocabulary or edits a cramped owner, unify it
in this slice or add a unification slice to the plan. For a shared mechanism
first identified during implementation, inspect the prior art from
[`card-batch`](card-batch.md) and record what you adopt or diverge from in
`scratch/plan.md` before finishing the slice.
Keep offers complete under `skip_trivial`, preserve replay/forks and viewer
privacy, append (never reorder) v11 observation columns, leave frozen v9/v10
inputs untouched, and retire removed enum/record tokens in
`managym/src/cards/token_renames.rs` so `tests/model/test_pinned_pilot.py`
stays at zero drift.

**Write directed regression tests.** Read the relevant regression and edge-case
tests in [Phase](https://github.com/phase-rs/phase),
[Forge](https://github.com/Card-Forge/forge) and [XMage](https://github.com/magefree/mage),
starting with the cases referenced in the plan. Recreate applicable interactions
with managym's Rust fixtures and assert the rules outcome that exposes the bug.

**Update ledgers and defer branch-wide refreshes.** Update the set ledger
(`fdn.jsonl`, `fra.jsonl`, etc.) for the cards built in this slice; mark cards
waiting on another Task's authority pending rather than adding shortcuts. Run
the slice's directed interaction tests alongside the affected card roots. Defer
`scripts/refresh_academy_fixtures.py` and `scratch/tour.yaml` updates until
the final build slice or review-fix pass.

**Run handoff checks before review.** On the last build slice or review-fix pass,
run the [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks)
and record the results with the tested commit in `scratch/plan.md`.
