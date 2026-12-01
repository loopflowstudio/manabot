---
extends: implement
---
## Card coverage

**One ~30–50 minute cohort slice per session.** Build the whole next mechanism
slice (one shared primitive and every card in the batch it unlocks, or 10–30
cards that already compose), or resolve the whole `card-review` fix and
simplification list in one pass. Stop after finishing that slice or fix pass
and return `iterate` if more slices remain—don't roll into a second planned
slice in the same session.

**Compose orthogonal, CR-faithful primitives.** Reshape cramped types before
adding multi-axis variants, and model rules state directly. When a new card
reuses an effect helper, check that its verb describes the action for every
caller. If it only fits the original use, rename it across callers in this slice.
Keep offers complete under `skip_trivial`, preserve replay/forks and viewer
privacy, append (never reorder) v11 observation columns, leave frozen v9/v10
inputs untouched, and retire removed enum/record tokens in
`managym/src/cards/token_renames.rs` so `tests/model/test_pinned_pilot.py`
stays at zero drift.

**Update ledgers and defer branch-wide refreshes.** Update the set ledger
(`fdn.jsonl`, `fra.jsonl`, etc.) for the cards built in this slice; mark cards
waiting on another Task's authority pending rather than adding shortcuts. Use
`cargo check --manifest-path managym/Cargo.toml -p managym-cards` while
authoring, then run the test roots mounting the changed set test files in one
`CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml -p
managym-cards --test <root> ...` invocation (see
`managym/cards/tests/cards/README.md`) plus directed interaction tests — one
Cargo build at a time, running directed filters in `rules_tests`,
`conformance_tests` or `scenario_tests` only when the slice also touched
`managym/state/` or `managym/src/`, and leaving the full debug workspace suite
to CI. Defer `scripts/refresh_academy_fixtures.py` and `scratch/tour.yaml`
updates until the final build slice or review-fix pass.
