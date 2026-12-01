---
extends: concept-review
---
## Card coverage

Record each finding, its narrow reproduction and the affected file or symbol
on the review page for `realign`. When the inherited concept pass skips,
run the cross-consumer checks below and rewrite the page only if one fails.

1. **Outward contracts and rules.** Check new or changed rules types, wire/JSON
   fields, v11 observation columns, learning tokens, Commands, offer shapes and
   Academy prompts against the Comprehensive Rules. Flag broken replay/forks,
   missing stale rejection, viewer-privacy leaks, silent choice truncation or
   frozen input-version drift. When payment changed, verify competing legal
   spends (auto spends the most restricted applicable pooled mana first, manual
   keeps meaningful choices, receipt separates committed contributions from
   floating mana).
2. **Inward composability.** Trace at least two cards through each new or
   changed mechanism. Identify who owns its caches and where work grows with
   board size. Check that the plan names stress shapes for `card-perf` to measure.
   Flag card-specific engine dispatch, duplicated rules state, adapters,
   fused multi-axis variants and obsolete predecessors. The next 20 cards of
   the same kind should need only card-file edits.
3. **Prior art in other MTG engines.** When adding or reshaping a shared
   mechanism, inspect how [Phase (`phase-rs/phase`)](https://github.com/phase-rs/phase)
   — Rust peer (`crates/engine/src/game/{casting,mana_payment,payment_transaction,layers,static_source_index,trigger_index,triggers,ledger,replacement}.rs`,
   `crates/engine/src/types/{mana,game_state_size}.rs`) — as well as
   [Forge](https://github.com/Card-Forge/forge) and
   [XMage](https://github.com/magefree/mage) solve the same rules problem, and
   surface adoptable techniques that fit `managym`'s single-authority,
   RL/search, sequential-offer and append-only v11 constraints (skip parser, IR
   or storage rewrites).

   Use the adopt/diverge note in `scratch/plan.md` for this check. Cite it and
   verify it against the implementation. If it is missing or unchecked, inspect
   the relevant precedent now and put the checked note in the finding for
   `realign` to carry into the plan.
4. **Simplification and deletion.** Check the branch diff for duplicated
   helpers, dead code, unnecessary indirection, leftover scaffolding and stale
   tests, listing the deepest obsolete owner first.
   Apply the inherited disposition rule to cost flag bags, parallel value
   or layer algebras, duplicate cast-free verbs and hand-paired keyword lists.
5. **Workspace cross-consumer checks.** Read the recorded
   [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks)
   and run only the missing or stale checks from that list. Also run affected
   debug Rust tests (`rules_tests`, `scenario_tests` and touched card suites),
   plus `tests/model/test_pinned_pilot.py`, Academy fixture/schema parity and
   `uv run python scripts/public_api.py check` when those surfaces changed.
   Skip full games and training checks.
