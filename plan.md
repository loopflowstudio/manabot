# Plan: Key `scryfall_cards.json` by Printing ID with Token and Inset Faces

## Outcome & demo

`managym/tests/fixtures/scryfall_cards.json` becomes a printing-ID-keyed snapshot of Scryfall's native printing records for every non-fixture catalog `card`, `meld_result`, and printed `token` — including `id`, `set`, `layout`, and `card_faces` (transform/modal backs, Adventure/Omen/Prepare insets, and double-faced tokens). Two offline CI verifiers read this single snapshot, each owning different facts (see **Verifier ownership**): `check_scryfall.problems()` (run by `tests/infra/test_check_scryfall.py`) verifies printing structure and shell fields for all 2,145 catalog printings, including all 103 printed tokens and all 80 inset faces; `managym/tests/conformance_tests.rs` verifies rules text and keywords for every face. The `check_scryfall.py` CLI runs the same `problems()` against live or bulk Scryfall as the drift check.

**Headless acceptance demo** (after rebuilding the dev/release `managym` extension):

```sh
uv run python scripts/refresh_card_fixture.py --bulk .cache/scryfall/default-cards.jsonl.gz \
  && (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 --test conformance_tests) \
  && uv run --no-sync python -m pytest -q \
       tests/infra/test_check_scryfall.py \
       tests/infra/test_context_docs.py \
       tests/infra/test_ci_selection.py \
       tests/infra/test_verify_plan.py \
  && uv run --no-sync python managym/cards/tests/cards/check_scryfall.py \
       --bulk .cache/scryfall/default-cards.jsonl.gz
```

Success criteria:
- `refresh_card_fixture.py --bulk` writes `2,145` printing-keyed entries (one per `check.build_entries` row) with zero missing IDs.
- `conformance_tests` passes in debug (Oracle text and keywords for cards, back faces, meld results, 80 insets and 103 printed tokens; naming catalog derived directly from snapshot faces).
- All four Python test modules pass offline with zero network calls.
- `check_scryfall.py --bulk` prints `checked 2145 definitions, 0 problems` and exits `0`.

## Verifier ownership

Each fact has one comparer. Do not re-implement one side in the other language.

| Fact | Owner | Sources |
|---|---|---|
| Printing identity and structure: `id`, `set`, `layout`, `modal_back`, back/inset pairing, inset color derivation, CR 111.4 token naming, double-faced-token face selection | `check_scryfall.problems()` | snapshot (CI), live/bulk (drift) |
| Shell fields of every face: `name`, `type_line`, `mana_cost`, `colors`, `power`, `toughness`, `loyalty`, `defense` | `check_scryfall.problems()` | same |
| Known disagreements (`scryfall_exceptions.json`) and their stale check | `check_scryfall.problems()` — its only reader | same |
| Snapshot keys = catalog printings (no missing, no stale) | `tests/infra/test_check_scryfall.py` — asserted once | snapshot |
| Rules text (`text_box` vs `oracle_text`) and keyword flags of every face | `managym/tests/conformance_tests.rs` | snapshot |
| Which catalog rows are printings; reading Scryfall by ID (bulk or batched live) | `check_scryfall.build_entries` and one `printings(ids, bulk)` reader in `check_scryfall.py`; the refresher imports both | — |

Consequences: `conformance_tests.rs` loses its mana, colors, type-line, P/T and loyalty comparisons (already duplicated today by `test_native_catalog_face_join_and_snapshot_agreement`) and gains insets and tokens for text and keywords only. A future layout (e.g. `split` Rooms) is taught to `problems()` once; Rust only needs "the snapshot face with this name".

## Source of truth & affected surfaces

### Canonical records

1. **`managym/tests/fixtures/scryfall_cards.json`** — JSON object keyed by lowercase Scryfall printing UUID, sorted by key.
   - **Included printings:** every row in `managym.content_pool("world")["definitions"]` with `not fixture`, `kind in ("card", "meld_result", "token")`, and non-null `scryfall_id` (2,145 printings at base `440e0f514c`: 1,836 `normal`, 103 `token`, 89 `transform`, 49 `prepare`, 31 `adventure`, 25 `saga`, 6 `meld`, 6 `modal_dfc`).
   - **Excluded rows:** rules fixtures (`fixture=True`), `back_face` rows (covered by their front card's `card_faces[1]`), `emblem` rows (`scryfall_id: None`), and unprinted tokens (`scryfall_id: None`: `token.zeppelin`, `token.soldier_haste`).
   - **Schema (strict subset of Scryfall's printing JSON):**
     - Top-level: always `id`, `set`, `layout`, `name`, `type_line`, `keywords`; optional when present on Scryfall (never coercing absent to `[]` or `""`): `mana_cost`, `colors`, `color_indicator`, `power`, `toughness`, `loyalty`, `defense`, `oracle_text`, `card_faces`.
     - Per element of `card_faces`: `name`, `type_line`, plus optional when present on Scryfall: `mana_cost`, `colors`, `color_indicator`, `power`, `toughness`, `loyalty`, `defense`, `oracle_text`.
     - Preserving absent `card_faces[i].colors` on `adventure`/`prepare` printings is required so `check_scryfall.inset_face` derives inset colors from `mana_cost` + `color_indicator` while still honoring an explicit `colors: []` override.
     - Keeping `keywords` solely at top level (exact Scryfall schema) eliminates synthetic snapshot fields; `conformance_tests.rs` filters `keywords` to each face via a zero-regex keyword-line scanner (`face_keywords`), which probed 0 diffs across all 2,137 non-token faces (including `Odric, Blood-Cursed`), all 80 insets, and all 103 tokens.

2. **`managym/tests/fixtures/scryfall_exceptions.json`** — stale-checked exception table read only by `check_scryfall.py` (all three entries are shell fields, which Rust no longer compares).
   - Keyed by printing ID → field name → `{"engine": ..., "scryfall": ..., "reason": ...}`.
   - Initial contents (exact 3 tokens confirmed by live/bulk probes):
     - `9ed2d2f3-e1b0-41e0-a29d-31624e5e9004` (`token.bird_soldier_4_4_w_flying`, `thob`): `colors` (`engine: ["W"]`, `scryfall: []` — upstream Scryfall omission on `thob` token).
     - `d791c7af-1ba7-45ab-ad0c-be9ebc9e51f9` (`token.zombie_x_u`, `tc14`): `power` and `toughness` (`engine: "0"`, `scryfall: "*"` — creator sets X/X via `create_sized_token`).
     - `e04ca01e-d2ff-45ce-bf6f-9f756808c8fb` (`token.dragon_illusion_x_r_flying_haste`, `tvow`): `power` and `toughness` (`engine: "0"`, `scryfall: "*"` — creator sets X/X via `create_sized_token`).
   - **Absent / error semantics:** an exception suppresses a mismatch *only* when both `engine` and `scryfall` normalize to the pinned values and still disagree. If Scryfall fixes `thob` Bird Soldier or an exception ID disappears from the catalog, the Python check fails with a stale-exception error so the entry is deleted.

### Affected surfaces and consumers

| Surface | Role & change |
|---|---|
| `scripts/refresh_card_fixture.py` | Import `build_entries` and `printings(ids, bulk)` from `check_scryfall`; keep only `snapshot_printing(card)` (the projection) and the sorted printing-ID write. `--bulk <default-cards.jsonl.gz>` reads offline; the default is the batched live reader. Fail non-zero on any unresolved printing ID. No own HTTP code or `USER_AGENT`. |
| `managym/tests/fixtures/scryfall_cards.json` | Regenerated in the printing-ID schema (2,145 entries, including 103 tokens and 175 `card_faces` printings; removes 8 raw curl-appended full-payload entries). |
| `managym/tests/fixtures/scryfall_exceptions.json` | New minimal 3-token exception file pinning both engine and Scryfall values. |
| `managym/cards/tests/cards/check_scryfall.py` | Load `scryfall_exceptions.json`; apply and stale-check exceptions inside `problems(entry, card)` (expose `EXCEPTIONS` for the whole-catalog stale-ID check). Add `printings(ids, bulk=None)`: the existing bulk stream, or `POST /cards/collection` in 75-ID batches paced 0.15 s; it replaces per-ID `fetch()` in `main`. CLI flags and output are unchanged; a failed batch reports each of its IDs as unfetched and the run continues. |
| `tests/infra/test_check_scryfall.py` | Update `test_native_catalog_face_join_and_snapshot_agreement` to assert `set(snapshot) == {entry.row["scryfall_id"] for entry in entries}` (the one key-set equality), assert `set(check.EXCEPTIONS) <= set(snapshot)`, and run `check.problems(entry, snapshot[id])` across every catalog entry. Add unit tests for exception matching, mismatched-value failure and stale-exception failure, for the batched live reader (pacing, `not_found`, failed batch), and for `snapshot_printing` and the refresher's missing-ID exit. |
| `managym/tests/conformance_tests.rs` | Deserialize printing-keyed `FixturePrinting` + `FixtureFace` (`name`, `oracle_text`; top-level `keywords`). For every non-fixture `Card` (and its non-cleave `InsetSpell` against `card_faces[1]`), `BackFace` (via `card_of_face` → `card_faces[1]`), `MeldResult` and printed `Token` (the face whose name matches, with or without the `" Token"` suffix), compare only `face_keywords` flags and normalized `text_box` vs `oracle_text`; a definition with no snapshot entry or face is a failure. Delete the mana, colors, type-line, P/T and loyalty comparisons with `render_mana_cost`, `canonical_cost`, `render_type_line` and `engine_pt`. Do not read `scryfall_exceptions.json` or `explicit_token_names.json`. Update `naming_catalog_matches_printed_names_and_fixture_back_faces` to collect names from non-token snapshot entries and their `card_faces` (plus the 2 fixture back faces), eliminating the circular `registry.definition(id).inset` lookup. Rewrite the module header to state the division. |
| `tests/semantic/test_current_content.py` | Delete `test_scryfall_refresh_selects_the_conformance_snapshot_names` and the `scripts.refresh_card_fixture` import; the key-set equality lives in `test_check_scryfall.py`. |
| `.github/ci/select-tests.sh` & `scripts/verify_plan.py` (+ `tests/infra/test_ci_selection.py`, `tests/infra/test_verify_plan.py`) | Route `managym/tests/fixtures/scryfall_cards.json` to `rust python_unit semantic_conformance` (`SCRYFALL_CHECK` + `conformance_tests` in `verify_plan.py`), `scryfall_exceptions.json` to `python_unit` (`SCRYFALL_CHECK`), and `scripts/refresh_card_fixture.py` to `python_unit` (`SCRYFALL_CHECK`). |
| `managym/cards/AGENTS.md`, `managym/cards/tests/cards/README.md`, `managym/README.md`, header of `managym/cards/tests/cards/scryfall.rs` | Update authoring instructions: remove the obsolete `curl` + append-text workaround in `managym/cards/AGENTS.md`, point to `uv run python scripts/refresh_card_fixture.py` (with optional `--bulk`), document who checks what (structure and shell: `problems()` over the snapshot in CI; text and keywords: `conformance_tests`; `check_scryfall.py` CLI: live/bulk drift). Fix the `scryfall.rs` header, which says names and sets are confirmed online. Keep `managym/cards/AGENTS.md` strictly under 6,000 bytes (currently 5,764 B). |

## Boundaries & security

- **Offline CI guarantee:** Neither `conformance_tests.rs` nor `test_check_scryfall.py` makes any network request. All CI verification reads only checked-in fixtures.
- **Network use (maintenance scripts only):** `scripts/refresh_card_fixture.py` (without `--bulk`) and `check_scryfall.py` (without `--bulk`) read public Scryfall endpoints (`api.scryfall.com/cards/collection`) with the checker's generic `User-Agent` (no contact address), `Accept: application/json`, 30 s timeout, and 0.1–0.15 s pacing (~29 POSTs / ~5 s for the full 2,145-printing catalog). No credentials, secrets, or user data are transmitted. `lf security-review` is not needed.
- **Memory & runtime:** Streaming `default-cards.jsonl.gz` retains only the 2,145 matching printings (~5 MB peak RSS, ~3 s). Regenerated `scryfall_cards.json` stays ~1.1 MB (~32k lines, comparable to current 1.0 MB / 29k lines).
- **Zero content-digest / engine-state impact:** No files under `managym/cards/src/`, `managym/state/`, or `managym/src/` are modified, so `content_digest`, conformance receipts, and Academy fixtures do not move.

## What goes

- **Deleted symbols in `scripts/refresh_card_fixture.py`:** `registered_names()`, `oracle_cards()`, `face_keywords()`, `http_get()`, `USER_AGENT`, `BULK_INDEX`, and the flat `FIELDS` list (replaced by `snapshot_printing()` plus imports from `check_scryfall`).
- **Deleted in `check_scryfall.py`:** per-ID `fetch()` and the per-entry pacing loop in `main` (replaced by `printings(ids, bulk)`).
- **Deleted shell comparisons in `managym/tests/conformance_tests.rs`:** mana cost, colors, type line, P/T and loyalty, with `render_mana_cost`, `canonical_cost`, `render_type_line` and `engine_pt`; `problems()` owns them.
- **Deleted test:** `test_scryfall_refresh_selects_the_conformance_snapshot_names` in `tests/semantic/test_current_content.py`.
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

1. Add `printings(ids, bulk)` to `check_scryfall.py` (bulk stream or batched `/cards/collection`) and use it in `main`; rewrite `scripts/refresh_card_fixture.py` on top of `build_entries` + `printings` + `snapshot_printing`.
2. Create `managym/tests/fixtures/scryfall_exceptions.json` with the 3 known token exceptions.
3. Update `managym/cards/tests/cards/check_scryfall.py` to apply and stale-check `scryfall_exceptions.json`.
4. Build the dev `managym` extension (sequentially, `CARGO_BUILD_JOBS=2`), run `scripts/refresh_card_fixture.py --bulk .cache/scryfall/default-cards.jsonl.gz` to regenerate `managym/tests/fixtures/scryfall_cards.json`, and run `check_scryfall.py --bulk .cache/scryfall/default-cards.jsonl.gz` to confirm `checked 2145 definitions, 0 problems`.

### Pass 2: Offline verifiers (Rust `conformance_tests.rs` + Python tests)

1. Rewrite `managym/tests/conformance_tests.rs` for printing-keyed entries: text and keywords only, over cards, back faces, meld results, inset faces and printed tokens (`face_keywords`), shell comparisons deleted, and snapshot-only `naming_catalog_matches_printed_names_and_fixture_back_faces`.
2. Update `tests/infra/test_check_scryfall.py` to run `check.problems` over every printing in `scryfall_cards.json` (plus unit tests for `scryfall_exceptions.json` matching and stale detection, the batched live reader, `snapshot_printing`, and the refresher's missing-ID exit).
3. Delete the snapshot-names test and refresher import from `tests/semantic/test_current_content.py`.
4. Run `cargo nextest run --profile ci --test-threads 2 --test conformance_tests` and pytest on `tests/infra/test_check_scryfall.py`.

### Pass 3: CI routing, authoring docs, and full acceptance check

1. Update `.github/ci/select-tests.sh`, `scripts/verify_plan.py`, `tests/infra/test_ci_selection.py`, and `tests/infra/test_verify_plan.py` so edits to `scryfall_cards.json` trigger both Rust and Python Scryfall checks, and edits to `scryfall_exceptions.json` or `refresh_card_fixture.py` trigger the Python one.
2. Update the `managym/cards/tests/cards/scryfall.rs` module header (the four Markdown docs below are already updated in `write-docs`).
3. Run the full acceptance demo command above (plus `tests/infra/test_context_docs.py`, `tests/infra/test_ci_selection.py`, `tests/infra/test_verify_plan.py`, and `ruff check` on touched Python files).

## Docs written (`write-docs`)

- `managym/cards/tests/cards/README.md` — rewrote `## Scryfall printing check` around the printing-ID snapshot, `refresh_card_fixture.py` (live batched + `--bulk`), the offline CI verifier split (`test_check_scryfall.py` vs `conformance_tests`), `scryfall_exceptions.json` stale checks, and `check_scryfall.py` drift checks.
- `managym/cards/AGENTS.md` — replaced the old `check_scryfall.py`-only bullet and deleted the obsolete `curl` + append-text workaround (`5,791` bytes, under the `6,000`-byte limit).
- `managym/README.md` — updated the `scryfall_cards.json` paragraph under `## Build and test` for printing-ID snapshots, `refresh_card_fixture.py`, and the CI verifier split.
- `docs/development.md` — added `refresh_card_fixture.py` and `tests/infra/test_check_scryfall.py` to `### Card-batch handoff checks` and added the new CI routing rows for `scryfall_cards.json`, `scryfall_exceptions.json`, and `scripts/refresh_card_fixture.py`.

## Open questions (not blocking; see `.lf/scratch/concept-review.html`)

1. One comparer: port text and keywords to `problems()` and delete the Rust comparison. Separate outcome, about a day; loses cargo-only Oracle-text feedback. Not in this Task.
2. Fold drift into `refresh_card_fixture.py --check` and delete the `check_scryfall.py` CLI. Separate outcome, small. This Task keeps the CLI.
