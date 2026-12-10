---
extends: implement
---
## Card coverage

Read `managym/AGENTS.md` and `managym/cards/AGENTS.md` first.

- **Leave the engine cleaner than you found it.** Build one coherent slice per turn (next cohort slice or batched review fixes), reshaping cramped types and unifying split vocabularies instead of adding card-specific hacks. Record blocked cards and their dependencies in the plan rather than faking missing authority.
- **One CR concept, one type, the CR's word.** Give each new variant or field a `CR n.nx` cite and name it with that rule's noun. Add a fact rather than widening an existing one to cover a second rule. When a compact encoding departs from the CR's shape for speed, say which hot path in its doc comment; without one, model the CR fact.
- **Tests check the rules, not our reading of them.** For each shared mechanism and batch card, reproduce the scenarios Phase, Forge, and XMage test for it alongside our own in the affected card test roots.
- **Close the Oracle rulings.** Refresh printing metadata and use the [Oracle rulings ledger](../../managym/README.md#oracle-rulings-ledger) to classify every WotC ruling and record audited cards with none. Each testable ruling needs a directed Rust witness based on the ruling and the CR. Fix divergences here or file a bug Task and mark its reproducer `#[ignore = "<task ID>: <reason>"]` (six-hex ID or `MTG-<n>`). Use `needs` only for a named missing mechanic or card.
- **Leave `review.jsonl` untouched on admission.** Planning rows for admitted cards in `.lf/wave/coverage/review.jsonl` are inert and pruned by the coverage Wave; only add or update `defects` there when filing an open bug Task.
- **Keep rules and model contracts intact.** Complete offers under `skip_trivial`, exact replay/fork identity, strict viewer privacy, untouched frozen v9/v10/v11 inputs (leave legacy `v11` frozen for `0.4.0` removal), and removed tokens retired in `managym/src/cards/token_renames.rs` (`tests/model/test_pinned_pilot.py` at zero drift). A mechanic is only done when its live runtime state is projected into every active consumer: `Observation`, `Scene`, `text_observation`, and `Academy` (visible on the board/card/prompt), plus `known_decklist` when hidden information is involved.
- **Keep `.lf/scratch/plan.md` useful downstream.** Keep `## Shared mechanisms` and `## Stress shapes` current through review and `card-perf`. Run [handoff checks](../../docs/development.md#card-batch-handoff-checks) (rebuilt extension, printings/Scryfall/rulings refreshes, and Python checks) locally on the final slice or review-fix pass — never defer committed fixtures, rulings, or Python checks to CI. Run `scripts/refresh_academy_fixtures.py` only when the match-state hash version, rules behavior, or a demo/choice-navigation card changed.
