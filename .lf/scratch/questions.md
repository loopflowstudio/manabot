# MTG-763 decisions and assumptions

Headless kickoff choices (reversible):

1. **Store the prepared designation as `Modification::Prepared` (`EffectDuration::Indefinite`) in `GameState.effects`.**
   - Matches `Modification::PhasedOut`, `Modification::Saddled`, and `Modification::ModeChosen`.
   - Automatically makes a phased-out prepared permanent observable in `Observation` (`PermanentData.effects` / `Observation.effects`), v11 shared effects (`MODIFICATION_NAMES` + `runtime_tokens()`), LLM descriptions, and Scene (`scene/mod.rs`), prevents `interchangeable.rs` from collapsing phased-out prepared/unprepared permanents, clears automatically in `end_effects_on` on battlefield departure, and requires zero changes to `Permanent` footprint (`<= 168` bytes), `managym/__init__.pyi`, `tests/public_api.json`, v11 columns, or Scene `ObjectNode`.
   - Alternatives passed over:
     - `Permanent.prepared: bool`: would require either breaking v11 permanent columns / `FactKind` category size + published `managym.Permanent` API or leaving phased-out prepared designations unobservable in policy input and Scene.
     - Side table on `CastPermissions`: would leave phased-out prepared designations unobservable and duplicate departure cleanup and interchangeability logic.

2. **Remove the exiled prepared copy immediately on phase-out in `record_continuous`, backed by `grant_player` / SBA.**
   - Matches `unprepare_inset` (immediate removal) and `remove_permanent_from_combat` in `record_continuous`, so immediate post-phase-out inspection sees zero exiled copies without waiting for a priority round while SBA (`sba.rs:365`) independently enforces the same invariant via `preparation_source`.
   - Alternative passed over: SBA-only cleanup, which would leave the copy in exile until the next SBA check and leave stale grants across phase-out.

3. **Handle prepared inset recreation in `end_effects` whenever any `Modification::PhasedOut` record ends on a live permanent, after `refresh_control()`.**
   - Unifies `phase_in` (CR 702.26a) with any duration-bounded `PhasedOut` expiry (`EndOfTurn` in tests, or future source-bound phasing effects) behind one path and guarantees the recreated copy uses the permanent's current controller.
   - Alternative passed over: hooking only `Game::phase_in`, which would miss non-`Indefinite` `PhasedOut` expiry.

4. **Phasing in while copying an object with no prepare spell creates no copy and leaves the prepared designation intact (CR 723.3).**
   - CR 723.3 removes the prepared designation only on casting the associated copy, `Effect::Unprepare`, or leaving the battlefield. If the permanent has no `InsetSpell::Prepared` at phase-in, `create_prepared_copy` simply does nothing.
   - Alternative passed over: clearing `Modification::Prepared` when phasing in without an inset.
