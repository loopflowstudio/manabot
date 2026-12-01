# MTG-589 assumptions and questions

Recorded during headless kickoff (2026-12-01). All reversible; defaults taken in `scratch/plan.md`:

1. **Zero `unreviewed` enforcement in `cr_examples_ledger.rs`:**
   Once Pass 3 resolves the last of the 144 unreviewed rows, `cr_examples_ledger_is_valid` rejects `Status::Unreviewed` anywhere in the 278-entry ledger (rather than maintaining a partial section allowlist). Task 3 covers set release notes / rulings, not additional CR examples.
2. **Full-card fidelity gate carried forward from MTG-588:**
   Cards with any ability needing an unimplemented keyword mechanic or major subsystem (`Guile`, `Wheel of Sun and Moon`, `Yixlid Jailer`, `Ashiok, Wicked Manipulator`, `Sutured Ghoul`, `Duplicant`, `Cytoshape`, `Vesuvan Doppelganger`) stay `needs` rows rather than authoring partial cards.
3. **Indefinite `Effect::BecomeCopy` in Pass 3; temporary copy effects stay `needs`:**
   Exposing `Effect::BecomeCopy` over existing `Object::become_copy_of` unlocks 5 CR examples (`201.5b #3`, `202.3b #3`, `707.4 #1`, `707.9a #1`, `707.11 #1`). Temporary duration copy effects (`701.27d #2` Cytoshape) require Layer 1 continuous effect records and stay `needs: ["temporary-copy-effects"]`.
4. **Innistrad Werewolf last-turn spell tracking in Pass 3:**
   Adding last-turn spell counts to `TurnState` + `TriggerCondition::Transforms` unlocks 5 DFC examples (`202.3b #1`, `202.3b #2`, `701.27c #1`, `701.27d #1`, `707.8a #1`).
5. **Generic `701.12a #1` (exchange control) stays `needs: ["exchange-control"]`:**
   No card is named by CR 701.12a #1 and `cards::observability` requires every `Effect` variant to be printed by a registered card; avoided inventing an unrequested card just to satisfy observability.
6. **Pass 3 risk-held fallback:**
   Any Pass 3 primitive that turns out to require a deeper subsystem (such as `Altered Ego` chained `EntersAsCopy`, `Arbiter of the Ideal` pre-ETB continuous grant, or `Elvish Refueler` mana-ability exhaust timing) may cleanly move to a `needs` row without blocking the rest of the ledger.
7. **Regular non-promo first printings:**
   Same rule as MTG-588: select the earliest English paper non-promo, non-showcase, non-etched printing for each card's set module and Scryfall UUID (cached in `/tmp/mtg589-debut-printings.json`).
