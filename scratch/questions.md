# Open questions

1. **Stack on MTG-578 (PR #718) or wait for merge?** Taken: sync `main` if #718 has merged by Pass 1, else `lf sync MTG-578` (reversible with `lf sync main`). Passed over: printed-only on main (leaves Olivia unproven, conflicts in `check_state_triggers`).
2. **If the `TriggerIndex.kinds` guard measures over the Engine Budget:** taken: conservative permanent-only board hint that falls through to the index, no parity assertion. Passed over: making the index build cheaper first.
3. **Abilities stay on the stack through resolution (review 2 Q1)?** Taken: 1a, file it separately and measure first; this Task builds the `resolving_state_trigger` field written to be deleted whole by that change. Passed over: doing it here (moves every digest and mid-resolution policy input, person decisions).
4. **`docs/engine.md` hunk ahead of the code (review 2 Q2)?** Taken: 2a, keep and correct in Pass 1; revert if the Task stops before the code exists.
5. **Where does `settle_event_boundary` live?** Keep it in `triggers.rs` beside the private capture function. Day and night still use the shared sync method.
6. **How do the tests reach transient type and ability loss?** Use constructed spell programs for those sequences and Airbender Ascension for the printed blink. Compare native snapshot digests at the suspended choice and after resuming it.
7. **Where do the regenerated receipts go?** Add `state-triggers` receipts alongside the prior recordings and point the current checks at them.
8. **Which printing rows belong in this pass?** Keep the generated Emperor Crocodile rows. The same Scryfall snapshot also proposes updates for already installed FRA and other cards, which are outside this pass.
9. **Review 3 Q1 (granted double-trigger assertion and `is_state`)?** Taken: 1a, both in Pass 4. **Q2 (file the stack-through-resolution Task now)?** Taken: 2a, file at ship time from `## Deferred findings`.
10. **How does the blink test catch a duplicate during resolution?** Fork the position with the Ogre's trigger on the stack and move Olivia to the graveyard in one branch. Resolve exactly one trigger in each branch to exercise the original blink and the case where the condition holds as resolution begins.
11. **Where should the event-kind fast path live?** Keep it in `TriggerIndex::sources` so both event matching and state-trigger capture skip scans for absent kinds.
12. **Crocodile's trigger text (QA)?** It reads "When the number of each other creature you control = 0: Sacrifice this" from the shared `Condition::Compare` fallback. Taken: leave it; rewording the fallback for `count() == 0` also changes `vow.rs:3335` and recorded text evidence. Candidate follow-up: a natural "you control no other creatures" phrase for zero-count comparisons.
