# Kickoff assumptions (headless)

1. **Shared stale-checked exception table (`managym/tests/fixtures/scryfall_exceptions.json`) vs editing `scryfall_cards.json` or `tokens.rs`:**
   - **Chosen:** Pin the 3 known Scryfall-vs-engine token field discrepancies (`token.bird_soldier_4_4_w_flying` missing `W` on Scryfall `thob`; `token.dragon_illusion_x_r_flying_haste` and `token.zombie_x_u` `0/0` unset base vs Scryfall `*/*`) in `managym/tests/fixtures/scryfall_exceptions.json`, read and stale-checked by both `check_scryfall.py` and `conformance_tests.rs`.
   - **Passed over:** Hand-editing `scryfall_cards.json` (silently overwritten on the next refresh) or changing `tokens.rs` (shifts `content_digest` and invalidates conformance receipts/Academy fixtures without solving Scryfall's `thob` Bird Soldier bug).
   - **Reversible:** Deleting `scryfall_exceptions.json` and adjusting the 3 tokens or checks is a self-contained diff.

2. **Default live source in `scripts/refresh_card_fixture.py`:**
   - **Chosen:** Default to Scryfall `POST /cards/collection` (75-ID batches, 0.15 s paced, ~5 s total, matching `scripts/cards/arena_ids.py`) alongside `--bulk <default-cards.jsonl.gz>` for offline refreshes.
   - **Passed over:** Downloading the 78 MB `default_cards` bulk archive by default on every run (slower, 13x more bandwidth, lags behind newly spoiled printings).
   - **Reversible:** Adding or switching to a bulk-download fallback is isolated to `scripts/refresh_card_fixture.py`.
