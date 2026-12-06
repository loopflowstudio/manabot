---
extends: implement
---
## Card coverage

Read `managym/AGENTS.md` and `managym/cards/AGENTS.md` first.

- **Leave the engine cleaner than you found it.** Build one coherent slice per turn (next cohort slice or batched review fixes), reshaping cramped types and unifying split vocabularies instead of adding card-specific hacks. Record blocked cards and their dependencies in the plan rather than faking missing authority.
- **Tests check the rules, not our reading of them.** For each shared mechanism and batch card, reproduce the scenarios Phase, Forge, and XMage test for it alongside our own in the affected card test roots.
- **Close the Oracle rulings.** Refresh printing metadata and use the [Oracle rulings ledger](../../managym/README.md#oracle-rulings-ledger) to classify every WotC ruling and record audited cards with none. Each testable ruling needs a directed Rust witness based on the ruling and the CR. Fix divergences here or file a bug Task and mark its reproducer `#[ignore = "<task ID>: <reason>"]` (six-hex ID or `MTG-<n>`). Use `needs` only for a named missing mechanic or card.
- **Close covered obligations.** When a card is admitted and a directed test covers its review obligation, remove its Oracle ID row from `.lf/wave/coverage/review.jsonl`, keeping only `oracle_id` and `defects` for open bugs. Use the coverage report in [card-batch](card-batch.md) to identify the row.
- **Keep rules and model contracts intact.** Complete offers under `skip_trivial`, exact replay/fork identity, strict viewer privacy, append-only v11 observations, untouched frozen v9/v10 inputs, and removed tokens retired in `managym/src/cards/token_renames.rs` (`tests/model/test_pinned_pilot.py` at zero drift).
- **Keep `.lf/scratch/plan.md` useful downstream.** Keep `## Shared mechanisms` and `## Stress shapes` current through review and `card-perf`. Defer `scripts/refresh_academy_fixtures.py` and [handoff checks](../../docs/development.md#card-batch-handoff-checks) to the final slice or review-fix pass.
