---
extends: builtin
---
## In this repository

- Keep runs, builds, and `ETUDE_HOME` under ignored `.runs/`; never induce load ([TESTING.md](../../TESTING.md)). Build the native extension once after Rust edits.
- When `MATCH_STATE_HASH_VERSION`, rules behavior, or a card referenced by Academy demos or conformance matchups changes, run `uv run --extra dev python scripts/refresh_academy_fixtures.py`, verify [conformance fixtures](../../conformance/README.md), and re-record the three canonical receipts in place with `./scripts/record-conformance` (never add suffixed copies). Adding unrelated cards leaves them unchanged.
- When updating `.lf/qa/<surface>.md`, edit existing `##` sections in place with current commands only — never append per-Task diaries or `.runs/` script paths, and stay within the byte cap in `tests/infra/test_context_docs.py`.
