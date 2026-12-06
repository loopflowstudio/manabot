# Plan: Key `scryfall_cards.json` by Printing ID with Token and Inset Faces

## Outcome & demo

`managym/tests/fixtures/scryfall_cards.json` becomes a printing-ID-keyed snapshot of Scryfall's native printing records for every non-fixture catalog `card`, `meld_result`, and printed `token` — including `id`, `set`, `layout`, and `card_faces` (transform/modal backs, Adventure/Omen/Prepare insets, and double-faced tokens). Both offline CI verifiers (`managym/tests/conformance_tests.rs` in Rust and `tests/infra/test_check_scryfall.py` in Python) verify all 2,145 catalog printings offline against this single snapshot, including all 103 printed tokens and all 80 inset faces, reducing `managym/cards/tests/cards/check_scryfall.py` to a live/bulk Scryfall drift check.

**Headless acceptance demo** (after rebuilding the dev/release `managym` extension):

```sh
uv run python scripts/refresh_card_fixture.py --bulk .cache/scryfall/default-cards.jsonl.gz \
  && (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 --test conformance_tests) \
  && uv run --no-sync python -m pytest -q \
       tests/infra/test_check_scryfall.py \
       tests/semantic/test_current_content.py \
       tests/infra/test_context_docs.py \
       tests/infra/test_ci_selection.py \
       tests/infra/test_verify_plan.py \
  && uv run --no-sync python managym/cards/tests/cards/check_scryfall.py \
       --bulk .cache/scryfall/default-cards.jsonl.gz
```

Success criteria:
- `refresh_card_fixture.py --bulk` writes `2,145` printing-keyed entries (matching `registered_printing_ids()`) with zero missing IDs.
- `conformance_tests` passes in debug (cards, back faces, meld results, 80 insets, 103 printed tokens, naming catalog derived directly from snapshot faces, zero stale entries or exceptions).
- All five Python test modules pass offline with zero network calls.
- `check_scryfall.py --bulk` prints `checked 2145 definitions, 0 problems` and exits `0`.

## Source of truth & affected surfaces

### Canonical records

1. **`managym/tests/fixtures/scryfall_cards.json`** — JSON object keyed by lowercase Scryfall printing UUID, sorted by key.
   - **Included printings:** every row in `managym.content_pool("world")["definitions"]` with `not fixture`, `kind in ("card", "meld_result", "token")`, and non-null `scryfall_id` (2,145 printings at base `440e0f514c`: 1,836 `normal`, 103 `token`, 89 `transform`, 49 `prepare`, 31 `adventure`, 25 `saga`, 6 `meld`, 6 `modal_dfc`).
   - **Excluded rows:** rules fixtures (`fixture=True`), `back_face` rows (covered by their front card's `card_faces[1]`), `emblem` rows (`scryfall_id: None`), and unprinted tokens (`scryfall_id: None`: `token.zeppelin`, `token.soldier_haste`).
   - **Schema (strict subset of Scryfall's printing JSON):**
     - Top-level: always `id`, `set`, `layout`, `name`, `type_line`, `keywords`; optional when present on Scryfall (never coercing absent to `[]` or `""`): `mana_cost`, `colors`, `color_indicator`, `power`, `toughness`, `loyalty`, `defense`, `oracle_text`, `card_faces`.
     - Per element of `card_faces`: `name`, `type_line`, plus optional when present on Scryfall: `mana_cost`, `colors`, `color_indicator`, `power`, `toughness`, `loyalty`, `defense`, `oracle_text`.
     - Preserving absent `card_faces[i].colors` on `adventure`/`prepare` printings is required so `check_scryfall.inset_face` (and Rust equivalent) derives inset colors from `mana_cost` + `color_indicator` while still honoring an explicit `colors: []` override.
     - Keeping `keywords` solely at top level (exact Scryfall schema) eliminates synthetic snapshot fields; `conformance_tests.rs` filters `keywords` to each face via a zero-regex keyword-line scanner (`face_keywords`), which probed 0 diffs across all 2,137 non-token faces (including `Odric, Blood-Cursed`), all 80 insets, and all 103 tokens.

2. **`managym/tests/fixtures/scryfall_exceptions.json`** — shared, stale-checked exception table read by both `check_scryfall.py` and `conformance_tests.rs` (same pattern as `managym/cards/tests/fixtures/explicit_token_names.json`).
   - Keyed by printing ID → field name → `{"engine": ..., "scryfall": ..., "reason": ...}`.
   - Initial contents (exact 3 tokens confirmed by live/bulk probes):
     - `9ed2d2f3-e1b0-41e0-a29d-31624e5e9004` (`token.bird_soldier_4_4_w_flying`, `thob`): `colors` (`engine: ["W"]`, `scryfall: []` — upstream Scryfall omission on `thob` token).
     - `d791c7af-1ba7-45ab-ad0c-be9ebc9e51f9` (`token.zombie_x_u`, `tc14`): `power` and `toughness` (`engine: "0"`, `scryfall: "*"` — creator sets X/X via `create_sized_token`).
     - `e04ca01e-d2ff-45ce-bf6f-9f756808c8fb` (`token.dragon_illusion_x_r_flying_haste`, `tvow`): `power` and `toughness` (`engine: "0"`, `scryfall: "*"` — creator sets X/X via `create_sized_token`).
   - **Absent / error semantics:** an exception suppresses a mismatch *only* when both `engine` and `scryfall` normalize to the pinned values and still disagree. If Scryfall fixes `thob` Bird Soldier or an exception ID disappears from the catalog, both Rust and Python fail with a stale-exception error so the entry is deleted.

### Affected surfaces and consumers

| Surface | Role & change |
|---|---|
| `scripts/refresh_card_fixture.py` | Export `registered_printing_ids()`. Accept `--bulk <default-cards.jsonl.gz>` (offline stream) or default to Scryfall `/cards/collection` in 75-ID batches (0.15s paced, ~5s for 2,145 IDs). Project each printing through `snapshot_printing(card)` and write sorted printing-ID JSON. Fail non-zero on any unresolved printing ID. |
| `managym/tests/fixtures/scryfall_cards.json` | Regenerated in the printing-ID schema (2,145 entries, including 103 tokens and 175 `card_faces` printings; removes 8 raw curl-appended full-payload entries). |
| `managym/tests/fixtures/scryfall_exceptions.json` | New minimal 3-token exception file pinning both engine and Scryfall values. |
| `managym/cards/tests/cards/check_scryfall.py` | Load `scryfall_exceptions.json`; apply and stale-check exceptions inside `problems(entry, card)` (and expose `EXCEPTIONS` for offline whole-catalog stale-ID verification). No change to CLI flags or live/bulk behavior beyond honoring/stale-checking exceptions. |
| `tests/infra/test_check_scryfall.py` | Update `test_native_catalog_face_join_and_snapshot_agreement` to assert `set(snapshot) == {entry.row["scryfall_id"] for entry in entries}`, assert `set(check.EXCEPTIONS) <= set(snapshot)`, and run `check.problems(entry, snapshot[id])` across every catalog entry (cards, back faces, insets, meld results, tokens). Add unit tests covering exception matching, mismatched-value failure, and stale-exception failure. |
| `managym/tests/conformance_tests.rs` | Deserialize printing-keyed `FixturePrinting` + `FixtureFace` and `scryfall_exceptions.json` + `explicit_token_names.json`. Verify every non-fixture `Card` (including its non-cleave `InsetSpell` against `card_faces[1]`), `BackFace` (via `card_of_face` → `card_faces[1]`), `MeldResult`, and printed `Token` (CR 111.4 naming, `"Token "` type prefix, `double_faced_token` face selection) for `id`, `set`, `layout`, `modal_back`, `name`, `mana_cost`, `colors`, `type_line`, `power`, `toughness`, `loyalty`, `defense`, `face_keywords`, and normalized `text_box` vs `oracle_text`. Verify zero stale fixture printings and zero stale exceptions. Update `naming_catalog_matches_printed_names_and_fixture_back_faces` to collect names directly from non-token snapshot entries and their `card_faces` (plus the 2 fixture back faces), eliminating the circular `registry.definition(id).inset` lookup. |
| `tests/semantic/test_current_content.py` | Import `registered_printing_ids` and assert `registered_printing_ids() == sorted(json.loads(snapshot.read_text()))`. |
| `.github/ci/select-tests.sh` & `scripts/verify_plan.py` (+ `tests/infra/test_ci_selection.py`, `tests/infra/test_verify_plan.py`) | Route `managym/tests/fixtures/scryfall_cards.json` and `scryfall_exceptions.json` to `rust python_unit semantic_conformance` (and `SCRYFALL_CHECK` + `conformance_tests` in `verify_plan.py`), and `scripts/refresh_card_fixture.py` to `python_unit integration` (`SCRYFALL_CHECK` + `tests/semantic/test_current_content.py`). |
| `managym/cards/AGENTS.md`, `managym/cards/tests/cards/README.md`, `managym/README.md` | Update authoring instructions: remove the obsolete `curl` + append-text workaround in `managym/cards/AGENTS.md`, point to `uv run python scripts/refresh_card_fixture.py` (with optional `--bulk`), document that CI now verifies tokens and insets offline against `scryfall_cards.json` while `check_scryfall.py` is the live/bulk Scryfall drift check. Keep `managym/cards/AGENTS.md` strictly under 6,000 bytes (currently 5,764 B). |

## Boundaries & security

- **Offline CI guarantee:** Neither `conformance_tests.rs`, `test_check_scryfall.py`, nor `test_current_content.py` makes any network request. All CI verification reads only checked-in fixtures.
- **Network use (maintenance scripts only):** `scripts/refresh_card_fixture.py` (without `--bulk`) and `check_scryfall.py` (without `--bulk`) read public Scryfall endpoints (`api.scryfall.com/cards/collection`, `api.scryfall.com/cards/{id}`) with `User-Agent`, `Accept: application/json`, 30 s timeout, and 0.1–0.15 s pacing (~29 POSTs / ~5 s for the full 2,145-printing catalog). No credentials, secrets, or user data are transmitted. `lf security-review` is not needed.
- **Memory & runtime:** Streaming `default-cards.jsonl.gz` retains only the 2,145 matching printings (~5 MB peak RSS, ~3 s). Regenerated `scryfall_cards.json` stays ~1.1 MB (~32k lines, comparable to current 1.0 MB / 29k lines).
- **Zero content-digest / engine-state impact:** No files under `managym/cards/src/`, `managym/state/`, or `managym/src/` are modified, so `content_digest`, conformance receipts, and Academy fixtures do not move.

## What goes

- **Deleted symbols in `scripts/refresh_card_fixture.py`:** `registered_names()`, `oracle_cards()`, `face_keywords()`, `http_get()`, `BULK_INDEX`, and the flat `FIELDS` list (replaced by `registered_printing_ids()`, `fetch_collection()`, `load_bulk()`, and `snapshot_printing()`).
- **Deleted fixture bloat in `managym/tests/fixtures/scryfall_cards.json`:** All 2,137 name-keyed entries and the 8 raw curl-appended full Scryfall objects (`artist`, `prices`, `image_uris`, `purchase_uris`, etc.).
- **Deleted circular inset lookup in `managym/tests/conformance_tests.rs`:** `naming_catalog_matches_printed_names_and_fixture_back_faces` no longer reads `registry.definition(id).inset` because inset faces are in the snapshot.
- **Deleted prose in `managym/cards/AGENTS.md`:** The obsolete `curl` + "append text — loading and re-dumping JSON silently drops duplicate card names" bullet.
- **Explicit exclusions (do not touch):**
  - Frozen evidence/manifests mentioning `"source_uri": "managym/tests/fixtures/scryfall_cards.json"` (`managym/academy/packs/elemental-world/v2/manifest.json`, `experiments/protocols/elemental-183-eval-job.json`).
  - Card or token definitions in `managym/cards/src/` (no rules or `content_digest` changes).
  - Historical notes in `.lf/wave/coverage/research/`.

## Passes

### Pass 1: Fixture schema, refresher, and live/bulk end-to-end validation (highest risk first)

Prove the schema and exception inventory against the real live catalog and Scryfall `default-cards.jsonl.gz` first — if any of the 163 definitions added since MTG-603 has an unexpected field or text mismatch, this pass surfaces it immediately.

1. Rewrite `scripts/refresh_card_fixture.py` (`registered_printing_ids`, `snapshot_printing`, `--bulk`, default `/cards/collection`).
2. Create `managym/tests/fixtures/scryfall_exceptions.json` with the 3 known token exceptions.
3. Update `managym/cards/tests/cards/check_scryfall.py` to apply and stale-check `scryfall_exceptions.json`.
4. Build the dev `managym` extension (sequentially, `CARGO_BUILD_JOBS=2`), run `scripts/refresh_card_fixture.py --bulk .cache/scryfall/default-cards.jsonl.gz` to regenerate `managym/tests/fixtures/scryfall_cards.json`, and run `check_scryfall.py --bulk .cache/scryfall/default-cards.jsonl.gz` to confirm `checked 2145 definitions, 0 problems`.

### Pass 2: Offline verifiers (Rust `conformance_tests.rs` + Python tests)

1. Rewrite `managym/tests/conformance_tests.rs` for printing-keyed entries, `card_faces`, inset faces, printed tokens, `face_keywords`, `scryfall_exceptions.json`, and snapshot-only `naming_catalog_matches_printed_names_and_fixture_back_faces`.
2. Update `tests/infra/test_check_scryfall.py` to run `check.problems` over every printing in `scryfall_cards.json` (plus unit tests for `scryfall_exceptions.json` matching and stale detection) and add unit tests for `scripts/refresh_card_fixture.py` (`snapshot_printing`, `--bulk`, `/cards/collection`, missing IDs).
3. Update `tests/semantic/test_current_content.py` to assert `registered_printing_ids() == sorted(json.loads(snapshot.read_text()))`.
4. Run `cargo nextest run --profile ci --test-threads 2 --test conformance_tests` and pytest on `tests/infra/test_check_scryfall.py` and `tests/semantic/test_current_content.py`.

### Pass 3: CI routing, authoring docs, and full acceptance check

1. Update `.github/ci/select-tests.sh`, `scripts/verify_plan.py`, `tests/infra/test_ci_selection.py`, and `tests/infra/test_verify_plan.py` so edits to `scryfall_cards.json`, `scryfall_exceptions.json`, and `refresh_card_fixture.py` trigger both Rust and Python Scryfall checks.
2. Update `managym/cards/AGENTS.md` (verify `< 6,000` bytes), `managym/cards/tests/cards/README.md`, and `managym/README.md`.
3. Run the full acceptance demo command above (plus `tests/infra/test_context_docs.py`, `tests/infra/test_ci_selection.py`, `tests/infra/test_verify_plan.py`, and `ruff check` on touched Python files).
