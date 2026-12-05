# MTG-764 decisions and assumptions

Headless kickoff choices (reversible, recorded for ship-review):

1. **Keep the field name `from_prepared` across engine, observation, v11, Scene, and Experience instead of renaming it to `is_prepare_spell`.**
   - `StackObjectData.from_prepared` is on the published `0.3.x` Python surface (`managym/__init__.pyi`, `tests/public_api.json`), v11 `stack::FROM_PREPARED` and Scene `ObjectNode.from_prepared` are named policy columns, `CastChoices.from_prepared` is registered in `token_renames.rs`, and `StackEntryView.from_prepared` is on the `experience-v1` protocol. Keeping the name avoids a breaking minor-release change, column migration, or compatibility shim while correcting the rules value emitted into the flag.
   - Alternative passed over: adding a separate `prepare_spell` flag or renaming `from_prepared` with a deprecation wrapper. That would duplicate a boolean concept across every stack projection for no rules distinction.

2. **Do not add a new `was_cast` field on `SpellOnStack` / `StackObjectData` for this fix.**
   - Probed every `spell.cast_from`, `TriggerCondition::Prepared`, `SpellEntry`, and copy site in `managym/src/`: stack copies never emit `GameEvent::SpellCast`, never append to `turn.casts`, clear `spell.spent` to empty (`mana_spent == 0`), reset `leave_stack` to `Normal`, and have `is_card() == false` / `card_of() == None`, so every existing "was cast" / "cast from <zone>" guard already excludes stack copies.
   - Alternative passed over: adding `was_cast: bool` to `SpellOnStack` and `StackObjectData` / v11 / Scene. Because prepared spells cast from exile are themselves `ObjectKind::SpellCopy` (`is_copy == true`), a viewer cannot tell a 0-mana cast prepare spell from a stack copy via `is_copy` alone; if a future card requires an on-stack rules predicate distinguishing "was cast" from "was copied" for non-card spells (beyond `SpellCast` triggers and `spent`), that can add a dedicated `was_cast` field cleanly without blocking CR 723.3d.

3. **Say "prepare spell" for the stack flag in LLM text and Academy's badge; keep "prepared spell" only on Codie's cast trigger.** (Concept review replaced the kickoff choice of `"prepared spell"`.)
   - CR 723.3d and the ledger's XMage scenario give a copy the identity *prepare spell*. "Prepared spell" is Codie's term for a spell being cast; no source says a stack copy is one, and `ability.rs` previously said it is not. The trigger description `"(a prepared spell)"` stays true because the trigger only reads the flag at `SpellCast`.
   - Alternative passed over: `"prepared spell"` everywhere, matching Academy's old `'prepared'` badge. Reversible two-string change.

4. **Leave conformance receipts, Academy opening fixtures, pinned pilot fixtures, and `managym/perf/baseline.json` unchanged.**
   - Probed `conformance/`, `academy/`, `protocol/`, and `managym/tests/fixtures/`: no checked-in replay, opening fixture, or benchmark workload casts a prepare spell (`Codie, Ravenous Codex` appears only in catalog listings), and no card definition is modified.

5. **Keep the root plan, questions, and concept review scoped to MTG-764 during the sync onto `main`.**
   - MTG-227's versions remain in its main commit. Its deathtouch implementation and regression merge unchanged, independently of the prepare-spell copy path.

6. **Extend the existing counter-before-Codie Scene fixture for last-known information.** It already drives real priority and counter actions, so it now checks both the Scene flag and the native observation's zero mana spent on the resulting copy. The restored Craft with Pride scenario covers chaining with Fork, and Twinned Vision covers the flashback exit separately. The flashback fixture measures its draw count after Fork moves from the library to hand, so the count excludes setup.

7. **Use a scenario clone to try the Fork continuation.** The external Craft with Pride scenario checks that the original and copy make two Treasures. Cloning at priority also lets the test verify that copying the copy makes a third. Snapshot serialization has its own tests.

8. **Check a fresh replay without rewriting older recordings.** `from_prepared` is part of the canonical state digest, so a replay saved under the old rules can diverge if its final state contains a copied prepare spell or retains its last-known state. The replay format and check stay unchanged.

9. **Keep the root review files scoped to MTG-764 after the mirror-search merge.** MTG-740's tour and calibration choices remain in its main commit, and its experiment and search changes enter this branch unchanged.
