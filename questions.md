# Kickoff assumptions (headless)

1. **Shared stale-checked exception table (`managym/tests/fixtures/scryfall_exceptions.json`) vs editing `scryfall_cards.json` or `tokens.rs`:**
   - **Chosen:** Pin the 3 known Scryfall-vs-engine token field discrepancies (`token.bird_soldier_4_4_w_flying` missing `W` on Scryfall `thob`; `token.dragon_illusion_x_r_flying_haste` and `token.zombie_x_u` `0/0` unset base vs Scryfall `*/*`) in `managym/tests/fixtures/scryfall_exceptions.json`, read and stale-checked by both `check_scryfall.py` and `conformance_tests.rs`.
   - **Passed over:** Hand-editing `scryfall_cards.json` (silently overwritten on the next refresh) or changing `tokens.rs` (shifts `content_digest` and invalidates conformance receipts/Academy fixtures without solving Scryfall's `thob` Bird Soldier bug).
   - **Reversible:** Deleting `scryfall_exceptions.json` and adjusting the 3 tokens or checks is a self-contained diff.

2. **Default live source in `scripts/refresh_card_fixture.py`:**
   - **Chosen:** Default to Scryfall `POST /cards/collection` (75-ID batches, 0.15 s paced, ~5 s total, matching `scripts/cards/arena_ids.py`) alongside `--bulk <default-cards.jsonl.gz>` for offline refreshes.
   - **Passed over:** Downloading the 78 MB `default_cards` bulk archive by default on every run (slower, 13x more bandwidth, lags behind newly spoiled printings).
   - **Reversible:** Adding or switching to a bulk-download fallback is isolated to `scripts/refresh_card_fixture.py`.

# Concept review assumptions (headless, plan stage)

3. **Verifiers split by fact instead of both checking everything:**
   - **Chosen:** `check_scryfall.problems()` owns printing structure, shell fields and the exception table for every kind; `conformance_tests.rs` owns rules text and keywords for every face and drops its mana, colors, type-line, P/T and loyalty comparisons.
   - **Passed over:** The earlier plan, which re-implemented `problems()` in Rust (layout, token naming, inset colors, exceptions) so each new layout would be taught twice. Also passed over: porting text and keywords to Python for a single comparer (larger, loses cargo-only feedback).
   - **Reversible:** Restoring Rust shell comparisons is a self-contained diff in one test file. Note it removes checks from a Rust test the Task brief only said to update.

4. **One Scryfall reader, in `check_scryfall.py`:**
   - **Chosen:** `printings(ids, bulk)` serves both the refresher and the live check; the live check moves from per-ID GETs to batched `/cards/collection`. The refresher's `USER_AGENT` with a contact email is dropped for the checker's generic one.
   - **Passed over:** Separate `fetch_collection()`/`load_bulk()`/`registered_printing_ids()` in the refresher beside the checker's `fetch()`/`bulk_printings()`/`build_entries()`.
   - **Reversible:** Yes. If Scryfall asks automated clients for a contact address, restoring one is a one-line change that a person should choose.

# Implementation assumptions (headless)

5. Rust rejects ambiguous same-name token faces. The current 103 printed tokens each have one Scryfall face, but a future double-faced token can be joined by its printed name (allowing the engine's ` Token` suffix). If both Scryfall faces match that name, fail explicitly instead of picking one by text or duplicating Python's shell comparisons. Use a distinct face identity if that case enters the catalog.
6. Keep the native snapshot and catalog unchanged for the Pridemate self-reference. Rust accepts a token's exact printed name in place of `this token` only in an otherwise identical trailing `on ….` clause. This is comparison normalization, separate from the three pinned shell discrepancies.

## Compress assumption

7. The refresher needs only printed catalog rows. Keep the shared row filter in the checker and load full engine definitions only for face comparisons. Verify the choice by comparing a complete offline refresh with the committed snapshot.
