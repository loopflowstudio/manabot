---
extends: concept-review
---
## Card coverage

Record each finding, its narrow reproduction and the affected file or symbol
on the review page, update `## Review targets` in `.lf/scratch/plan.md` directly,
and return `advance|iterate|blocked` per `concept-review`. When the inherited
concept pass skips, run the cross-consumer checks below and rewrite the page only
if one fails.

1. **Outward contracts and rules.** Check new or changed rules types, wire/JSON
   fields, v11 observation columns, learning tokens, Commands, offers and
   Academy prompts against the Comprehensive Rules. Verify new marks and
   restriction badges on the affected card in a rendered Academy board.
   When combat rules expose a gap in grouped declarations, trace both attack
   requirements and restrictions through the grouped decision API and Academy draft.
   Flag broken replay/forks, missing stale rejection, viewer-privacy leaks,
   silent choice truncation or frozen input-version drift. When payment changed, verify competing legal
   spends (auto spends the most restricted applicable pooled mana first, manual
   keeps meaningful choices, receipt separates committed contributions from
   floating mana).
2. **Inward composability.** Trace an authored card through each changed
   mechanism and a second caller where one exists. Identify who owns its caches
   and where work grows with board size. Check the plan's stress shapes for `card-perf`.
   Flag card-specific engine dispatch, duplicated rules state, adapters,
   fused multi-axis variants and obsolete predecessors. For each new option,
   identify a card or required rules interaction that needs it. If none does,
   recommend cutting the option and the code that handles it.
3. **Check the fit of borrowed mechanisms.** Apply the engine constraints in
   [card-batch](card-batch.md) to the implementation. Look for missed interactions,
   scaling costs and rules spread across owners. For a missed interaction, record
   the source scenario and expected outcome in `## Review targets` for a directed
   Rust test.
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
   conformance or scenario filters. If frozen conformance fails, replay the
   recorded choices and compare outcomes before refreshing evidence. Identify
   the first changed behavior or explain which recorded identities moved.

   Also check `tests/model/test_pinned_pilot.py`, Academy fixture/schema parity and
   `uv run python scripts/public_api.py check` when those surfaces changed.
   Skip full games and training checks.
