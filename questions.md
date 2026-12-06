
### Sync onto main (869136957d)

Use main's eight generated JSON files as the regeneration base. Both parents
have identical authored Academy inputs (configs, Command IDs and labels);
replay those commands on the merged engine to refresh derived evidence.
The three active conformance receipts are canonical and the frozen parity
corpora stay untouched.

### Card review Pass 3 — blocked (`1bfde1e42e`)

1. **Challenged constraint (`msh/connive #3` & `GameEvent::Connived`):** Pass 20 declined to add `GameEvent::Connived` / `KeywordAction::Connive` (and APNAP multi-connive, CR 701.50c) and edited `managym/tests/fixtures/mechanic_rulings.jsonl:154` to delete `", and connive triggers still happen"` from `main`'s WotC release-note summary. Choose between:
   - **Option A (Recommended):** Restore `main`'s exact `msh/connive #3` summary, wire `GameEvent::Connived` / `KeywordAction::Connive` (mirroring `Surveilled`, ~15 small exhaustive arms, zero `size_of` change) + APNAP multi-connive queue, and make `msh/connive #2` and `#3` truthful witnesses so MSH closes at `0 needs`.
   - **Option B:** Restore `main`'s exact `msh/connive #3` summary and set its status back to `needs`, deferring connive triggers and MSH connive closure to the next MSH batch.
2. **Non-convergence after 3 review passes:** 12+ Phase/Forge/XMage edge-case scenarios from Pass 1/2 Target 4 remain missing (and `Super Intelligence` tested Aura cast fizzle rather than CR 608.2h), and the native `.so` was not rebuilt after merging `e0edc033dc` (`public_api.py check` fails on missing `format.BoosterCollation` and `check_scryfall.py` is unverified on `msh.hero_in_training`). Confirm whether the next pass should finish all remaining items in `.lf/scratch/plan.md` `## Review targets` before advancing.
