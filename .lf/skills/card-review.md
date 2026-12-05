---
extends: concept-review
---
## Card coverage

Record each finding with its narrow reproduction and file/symbol on the review page, update `## Review targets` in `.lf/scratch/plan.md` directly, and return `advance|iterate|blocked`. When the inherited concept pass skips, still run the cross-consumer checks below and rewrite the page only if one fails.

- **Rules & outward contracts:** Check changed rules types, JSON/wire fields, v11 columns, learning tokens, `Command`s, offers, and Academy prompts against the Comprehensive Rules. Verify new marks/badges on a rendered Academy board, and trace combat attack requirements/restrictions through grouped declarations. Flag broken replay/forks, missing stale rejection, viewer-privacy leaks, silent choice truncation, frozen input drift, or payment errors (auto spends most restricted pooled mana first; manual keeps meaningful choices; receipts separate committed spends from floating mana).
- **Composability & ownership:** Trace an authored card and a second caller through each changed mechanism; check cache ownership, board-size scaling, and `## Stress shapes` for `card-perf`. Cut card-specific dispatch, duplicated rules state, adapters, fused multi-axis variants, and options with no card caller.
- **Other engines' tests:** Tests that only confirm the implementer's reading of a card are not enough. Check that each shared mechanism and card reproduces the scenarios Phase, Forge and XMage test for it ([card-batch](card-batch.md) lists where). For a missing scenario, put its source and expected outcome in `## Review targets`.
- **Simplification:** List duplicated helpers, dead code, cost flag bags, parallel value/layer algebras, duplicate cast-free verbs, and hand-paired keyword lists—deepest obsolete owner first.
- **Cross-consumer checks:** Run only missing or stale checks from [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks) and affected [card test roots](../../managym/cards/tests/cards/README.md) with `CARGO_BUILD_JOBS=2` (plus relevant rules/conformance filters). If frozen conformance fails, replay recorded choices to pinpoint the first changed behavior before refreshing receipts. Check `tests/model/test_pinned_pilot.py`, Academy fixture/schema parity, and `uv run python scripts/public_api.py check` when those surfaces moved. Skip full games and training checks.
