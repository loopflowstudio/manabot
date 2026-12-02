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
3. **Prior art in other MTG engines.** After the inherited citation check,
   look for rules edge cases, interactions and scaling traps that card text
   can miss, and whether a clearer split of module responsibilities would give
   each rule a single authority. Filter each borrowed pattern against
   Manabot's RL and self-play throughput, fast exact search forks, compact
   inline `Game` and `ManaCost` layouts, complete sequential offers with low
   branching under `skip_trivial`, catalog-keyed identities and learnable
   append-only v11 observations (skip parser, IR or storage rewrites). For a
   missed interaction, cite the source scenario and the expected rules outcome
   for a directed test using managym's Rust fixtures, for `realign` to plan.
4. **Simplification and deletion.** Check the branch diff for duplicated
   helpers, dead code, unnecessary indirection, leftover scaffolding and stale
   tests, listing the deepest obsolete owner first.
   Apply the inherited disposition rule to cost flag bags, parallel value
   or layer algebras, duplicate cast-free verbs and hand-paired keyword lists.
5. **Workspace cross-consumer checks.** Read the recorded
   [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks)
   and run only the missing or stale checks from that list. Run the affected
   [card test roots](../../managym/cards/tests/cards/README.md) together with
   `CARGO_BUILD_JOBS=2`. For engine or state changes, run the relevant rules,
   conformance or scenario filters. CI runs the full debug suite.

   Also check `tests/model/test_pinned_pilot.py`, Academy fixture/schema parity and
   `uv run python scripts/public_api.py check` when those surfaces changed.
   Skip full games and training checks.
