# Open questions & headless assumptions

1. **Pin `"fin"` in `CLOSED_SETS` now, or wait until FIN 4–7 land?**
   - **Assumption taken (changed by concept review, 2026-12-06):** pin both `("hob", 553)` and `("fin", <live count, 615 at the probe>)`.
   - **Why:** the gate checks that every *built* card printed in a set is audited; it has no notion of a fully built set, and FIN 1–3 meets it after this Task. `card-implement` and `card-review` already make each card batch classify its own cards' rulings, so the pin turns that prose into CI. Without it, `MTG-714` (checkout predates the ledger; its plan covers only `mechanic_rulings.jsonl`) can merge ~51 unaudited cards that no Task owns, and `MTG-710` inherits a failing `--set fin` census.
   - **Cost:** `MTG-714`, `MTG-710`, `MTG-715` and `MTG-713` must each audit their cards' Oracle rulings and bump the count before merging. `MTG-714` meets this on its next sync with main.
   - **Fallback:** if a FIN batch merges unaudited cards before this Task's final sync, leave `fin` unpinned and report the owed cards instead of absorbing them.
   - **Reversible:** delete the `("fin", …)` entry; then file a "Close Oracle rulings for FIN 4–7" Task, since `795ee9` does not name FIN.

2. **Which shared rulings go next?** Start with the 29-card FIN face cluster. It has the most rows per witness, and exposes whether a single catalog-wide test can replace Cecil-only examples. HOB Adventure and linked-ability witnesses remain in scope.
