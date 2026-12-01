---
extends: implement
---
## Card coverage

**One ~30–50 minute cohort slice per session.** Build the whole next mechanism
slice (one shared primitive and every card in the batch it unlocks, a
unification, or 10–30 cards that already compose), or resolve the whole
`card-review` fix and simplification list in one pass. Stop after finishing
that slice or fix pass and return `iterate` if more slices remain.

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

**Update ledgers and defer branch-wide refreshes.** Update the set ledger
(`fdn.jsonl`, `fra.jsonl`, etc.) for the cards built in this slice; mark cards
waiting on another Task's authority pending rather than adding shortcuts. Run
the slice's focused filter (`cargo test --manifest-path managym/Cargo.toml -p
managym-cards --test cards <set>::`) and directed interaction tests. Defer
`scripts/refresh_academy_fixtures.py` and `scratch/tour.yaml` updates until
the final build slice or review-fix pass.

**Run handoff checks before review.** On the last build slice or review-fix pass,
run the [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks)
and record the results with the tested commit in `scratch/plan.md`.
