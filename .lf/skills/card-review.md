---
extends: concept-review
---
## Card coverage

Judge the batch against three outcomes: CR-faithful behavior tested against other engines' real edge cases, orthogonal shared primitives, and clean cross-consumer contracts. Update `## Review targets` in `.lf/scratch/plan.md` directly and return `advance|iterate|blocked`; even when the inherited concept pass skips, run the cross-consumer checks below and rewrite the page only if one fails.

- **Other engines' tests:** Tests that only confirm the implementer's reading of a card are not enough. Check that each shared mechanism and batch card reproduces the scenarios Phase, Forge, and XMage test for it ([card-batch](card-batch.md) lists where); put any missing scenario (source and expected outcome) in `## Review targets`.
- **Oracle rulings:** Require `oracle_rulings_ledger` and `uv run --no-project python scripts/rulings_census.py --set <set>` to pass for the batch. Read the ruling and the CR against each referenced scenario, and confirm any ignored reproducer fails for its filed bug. Include tested, out-of-scope, blocked, and ignored-witness counts plus fixed or filed divergences in the PR.
- **Rules fidelity & outward contracts:** Check changed rules types, offers, payment behavior (auto spends most restricted mana first; manual keeps real choices), combat declarations, wire/v11 observations, and rendered Academy marks against the Comprehensive Rules. Flag broken replay/forks, viewer-privacy leaks, silent choice truncation, or frozen input drift.
- **Orthogonal primitives & deletion:** Trace an authored card and a second caller through each changed mechanism; check cache ownership, board scaling, and `## Stress shapes`. Cut card-specific dispatch, duplicated rules state, adapters, fused multi-axis variants, and dead helpers — deepest obsolete owner first.
- **Cross-consumer checks:** Run missing or stale [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks) and affected [card test roots](../../managym/cards/tests/cards/README.md) (`CARGO_BUILD_JOBS=2`). Replay recorded choices to pinpoint any conformance failure before re-recording the canonical receipts in place with `./scripts/record-conformance` (never add suffixed receipt copies); check `tests/model/test_pinned_pilot.py`, Academy fixtures, and `uv run python scripts/public_api.py check` when those surfaces moved.
