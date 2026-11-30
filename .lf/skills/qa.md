---
extends: builtin
---
## In this repository

Keep workloads, even one large board, outside tests ([TESTING.md](../../TESTING.md)).
Keep runs, builds and `ETUDE_HOME` under ignored `.runs/`. Build the extension
once after Rust edits. Check Limited legality changes against retained trophy
decks, including sideboards, both with and without their recorded pools.

When `MATCH_STATE_HASH_VERSION` changes, replay the live Academy fixtures with
`uv run --extra dev python scripts/refresh_academy_fixtures.py` and verify the
current [conformance fixtures](../../conformance/README.md). Check that recorded
commands still reach the expected decisions before recording new digests.
