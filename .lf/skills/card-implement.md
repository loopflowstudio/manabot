---
extends: implement
---
## Card coverage

**Build one planned slice per session.** Complete the next 30–50 minute
cohort slice or the batched review fixes. Return `iterate` if slices remain.
Treat engine clarity, simplicity, elegance and performance as goals alongside
faithful card behavior: leave each owner you touch cleaner and simpler than you
found it. Performance stays a goal of every slice. When the slice adds work
that grows with the board, record that large-board shape under
`## Stress shapes` so the base comparison and `card-perf`
[stress states](../../docs/development.md#stress-states) judge it; a changed
shared mechanism's design note points at that line. Claim a speedup only when
it is measured.

**Keep mechanism notes and stress shapes through review.** Collapse a
finished slice to one line with its commit, but leave `## Shared mechanisms`
and `## Stress shapes` in `scratch/plan.md` whole until review and `card-perf`
have used them. Write a shape noticed during implementation before the slice
ends.

**Compose orthogonal, CR-faithful primitives.** Reshape cramped types before
adding multi-axis variants, and model rules state directly. When a new card
reuses an effect helper, check that its verb describes the action for every
caller. If it only fits the original use, rename it across callers in this slice.
When the slice adds to a split vocabulary or edits a cramped owner, unify it
in this slice or add a unification slice to the plan. Each changed shared
mechanism has one design note under `## Shared mechanisms` (see
[`card-batch`](card-batch.md)): its cited engine source or regression, why it
adopts or diverges, and its directed Rust test. For a mechanism first
identified during implementation, write that note before finishing the slice.
Keep offers complete under `skip_trivial`, preserve replay/forks and viewer
privacy, append (never reorder) v11 observation columns, leave frozen v9/v10
inputs untouched, and retire removed enum/record tokens in
`managym/src/cards/token_renames.rs` so `tests/model/test_pinned_pilot.py`
stays at zero drift.

**Write directed regression tests.** Build the directed Rust test each design
note names, recreating the cited interaction with managym's fixtures and
asserting the rules outcome that exposes the bug. Read another engine's tests
([Phase](https://github.com/phase-rs/phase),
[Forge](https://github.com/Card-Forge/forge), [XMage](https://github.com/magefree/mage))
only when the cited source leaves a rules or scaling question open.

**Update ledgers and defer branch-wide refreshes.** Update the set ledger
(`fdn.jsonl`, `fra.jsonl`, etc.) for the cards built in this slice; mark cards
waiting on another Task's authority pending rather than adding shortcuts. Run
the slice's directed interaction tests alongside the affected card roots. Defer
`scripts/refresh_academy_fixtures.py` and `scratch/tour.yaml` updates until
the final build slice or review-fix pass.

**Run handoff checks before review.** On the last build slice or review-fix pass,
run the [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks)
and record the results with the tested commit in `scratch/plan.md`.
