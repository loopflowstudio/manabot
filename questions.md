# Open questions & headless assumptions

1. **Adding `"fin"` to `CLOSED_SETS` in `managym/tests/rules/oracle_rulings_ledger.rs`:**
   - **Assumption taken:** Add `("hob", 553)` to `CLOSED_SETS` (all 188/188 HOB targets are built), and leave `"fin"` out of `CLOSED_SETS` until FIN batches 4–7 land.
   - **Why:** FIN currently has 149/305 targets built and `MTG-714` (FIN 4) is actively running in parallel. `CLOSED_SETS` asserts that every card in `managym_cards::cards_printed_in(set)` is audited and matches a fixed total, so pinning `"fin"` now would break `MTG-714` on merge. Every FIN 1–3 row we add to `oracle_rulings.jsonl` and `oracle_rulings_none.txt` is still schema-, order-, classification-, and test-checked by `oracle_rulings_ledger_is_valid`, and verified zero-missing by `scripts/rulings_census.py --set fin`.
   - **Reversible:** One-line addition `("fin", 615)` in `CLOSED_SETS` if Jack Heart prefers forcing FIN 4–7 PRs to audit Oracle rulings inline as each batch lands.
