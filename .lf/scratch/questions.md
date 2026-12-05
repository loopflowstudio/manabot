# MTG-763 decisions and assumptions

Headless kickoff choices (reversible):

1. **Store the prepared designation as `Modification::Prepared` (`EffectDuration::Indefinite`) in `GameState.effects`.**
   - Matches `Modification::PhasedOut`, `Modification::Saddled`, and `Modification::ModeChosen`.
   - Automatically makes a phased-out prepared permanent observable in `Observation` (`PermanentData.effects` / `Observation.effects`), v11 shared effects (`MODIFICATION_NAMES` + `runtime_tokens()`), LLM descriptions, and Scene (`scene/mod.rs`), prevents `interchangeable.rs` from collapsing phased-out prepared/unprepared permanents, clears automatically in `end_effects_on` on battlefield departure, and requires zero changes to `Permanent` footprint (`<= 168` bytes), `managym/__init__.pyi`, `tests/public_api.json`, v11 columns, or Scene `ObjectNode`.
   - Alternatives passed over:
     - `Permanent.prepared: bool`: would require either breaking v11 permanent columns / `FactKind` category size + published `managym.Permanent` API or leaving phased-out prepared designations unobservable in policy input and Scene.
     - Side table on `CastPermissions`: would leave phased-out prepared designations unobservable and duplicate departure cleanup and interchangeability logic.

2. **Remove the exiled prepared copy immediately on phase-out in `record_continuous`; the lifecycle verbs alone own the copy.**
   - Matches `remove_permanent_from_combat` in `record_continuous` and XMage's `phaseOut`. Phase removes it at the next state-based check instead; no player acts in between, so the two are indistinguishable here.
   - Concept review dropped the planned `grant_player` gate: with the copy and its grant removed at phase-out and at unprepare, a permission-time check would guard a state that cannot exist.

3. **Remake the copy in `Game::phase_in`, after `refresh_control()`.**
   - `phase_in` already computes the permanents phasing in, and XMage and Phase both hook the phase-in operation itself.
   - Concept review replaced the kickoff choice of hooking `end_effects`. That hook existed to cover a `PhasedOut` record expiring by duration, which no card produces (six tests use it as a shortcut), and it would have made the generic record filter refresh control and create objects, including when it runs inside a zone move.
   - Consequence: a test that phases a prepared permanent out with `EndOfTurn` gets no copy back when the record expires. Tests here use `Indefinite`.

4. **Phasing in while copying an object with no prepare spell creates no copy and leaves the prepared designation intact (CR 723.3).**
   - CR 723.3 removes the prepared designation only on casting the associated copy, `Effect::Unprepare`, or leaving the battlefield. If the permanent has no `InsetSpell::Prepared` at phase-in, `create_prepared_copy` simply does nothing.
   - Alternative passed over: clearing `Modification::Prepared` when phasing in without an inset.

5. **Use CR 723.3 from the pinned 2026-11-06 rule ledger.**
   - The equivalent XMage and Phase witnesses use older 722.3 numbering.

6. **Test the announced cast before payment commits.**
   - The native targeting and payment prompts provide no cancel action, and
     `commit_spell_payment` moves the copy and unprepares its source. The
     Twofold Intent scenario checks the same copy remains in exile at the
     target prompt. No synthetic rollback path was added.

7. A prepared copy belongs to the exact source named by its grant. The
   two-Glasswright test checks that link for each source independently of
   the order in which the grants are stored.

QA (headless):

8. Fixed `MAX_DELAYED_EVENT_CODE` (8 → 9) and Molten Tide's waiting-trigger
   text in this Task rather than a separate one: Pyre Rhymer is a prepared
   card, the sweep reached it in 182 of 300 games, and the fix is one bound
   plus one phrase. Pre-existing on main since `ac7e2ee22c`.
