# MTG-763: Recreate prepared insets when permanents phase in

## Outcome & demo

When a prepared permanent phases out, its associated exiled spell copy ceases to exist immediately while the permanent retains its prepared designation (CR 722.3c, CR 702.26d). When that permanent phases back in, its current controller creates a fresh copy of its current copiable prepare spell in exile, linked to that exact permanent appearance (CR 722.3c).

Concrete headless acceptance check (currently failing with `(1, ["Craft with Pride"]) != (0, ["Twofold Intent"])`):

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --ignore-default-filter -p managym-cards --test sos prepared_designation_remakes_the_current_inset_when_phasing_in --test-threads 2
```

## Source of truth & affected surfaces

- **Canonical designation:** `Modification::Prepared` on `managym_state::effect::Modification` recorded as an `EffectDuration::Indefinite` `ContinuousEffect` targeting `Affected::Object(source)` (same pattern as `Modification::PhasedOut`, `Modification::Saddled`, and `Modification::ModeChosen`).
  - Absent record means the permanent is unprepared.
  - Leaving the battlefield calls `Game::end_effects_on(departing_object)` automatically, clearing the designation; `retire_permanent` invalidates the appearance so stale `ObjectId`s never match.
  - Phasing out adds `Modification::PhasedOut` without touching `Modification::Prepared`.
- **Associated exiled copy:** a `ZoneType::Exile` `ObjectKind::SpellCopy` with a `PlayGrant { keyword: Some(PlayKeyword::Prepared), source: Some(source), until: PlayDuration::WhileSourceOnBattlefield, .. }`.
  - Present while the prepared permanent is phased in and had an `InsetSpell::Prepared` when it became prepared or phased in.
  - Absent while phased out, after the copy is cast, after `Effect::Unprepare`, or if the permanent phased in while copying a card with no prepare spell.

### Consumers & transitions

1. **State & vocabulary (`managym/state/src/effect.rs`, `managym/src/flow/mana/profile.rs`, `managym/src/agent/observation.rs`, `managym/src/agent/ability_description.rs`, `managym/src/agent/record_vocabulary.rs`):**
   - Add unit variant `Modification::Prepared` and pass-through in `Modification::map_amount`.
   - Append `"Prepared"` to `MODIFICATION_NAMES` (51 -> 52) and map `Modification::Prepared => "Prepared"` in `ContinuousEffectData::of_modification`. `register_runtime_tokens` automatically registers `TokenKind::Variant("Modification::Prepared")` into `runtime_tokens()`, `record_vocabulary()`, `PROGRAM_VOCABULARY`, v11 `effects`/`effect_members`, and Scene (`scene/mod.rs` projects all `game.state.effects` automatically).
   - Add `Modification::Prepared` to `ability_description.rs`, `mana/profile.rs`, and the `omit` list of `witnesses!(out, Modification<EffectValue>; ...)` in `record_vocabulary.rs`.
   - Update `managym/cards/tests/cards/observability.rs` (`modification_seen` and `modification_witnesses`).

2. **Preparation lifecycle (`managym/src/flow/zones.rs`):**
   The lifecycle is one query and four verbs, the same split XMage uses (`setPrepared` / `createPreparedCopy` / `removePreparedCopy`):
   - `Game::is_prepared(&self, source: ObjectId) -> bool`: `self.state.effects.on(source).any(|e| e.modification == Modification::Prepared)`. No liveness check: departure ends the record through `end_effects_on`.
   - `Game::create_prepared_copy(&mut self, source: ObjectId)`: reads `self.copiable_object(source)` (layer-1 copy values included, preserving CR 722.3c / Croaking Counterpart behavior); with no `InsetSpell::Prepared` it does nothing; otherwise it creates the exiled `SpellCopy` under the permanent's current `controller`, records `capture_object_move`, and grants the `PlayKeyword::Prepared` `PlayGrant` bound to exact `source`.
   - `Game::remove_prepared_copy(&mut self, source: ObjectId)`: removes any live `prepared_copy(source)` from exile with `capture_object_move` and drops `PlayKeyword::Prepared` grants for `source`, keeping `Modification::Prepared`.
   - `Game::prepare_inset(&mut self, source: ObjectId)`: returns unless `!self.is_prepared(source)` and `self.copiable_object(source)` has an `InsetSpell::Prepared` (CR 722.3a). Records `Modification::Prepared` (`Indefinite`, `source: None`) via `apply_continuous`, then calls `create_prepared_copy(source)`. A phased-out permanent is never selected by an effect, so this takes no phased-out check.
   - `Game::unprepare_inset(&mut self, source: ObjectId)`: ends `Modification::Prepared` on `source` and calls `remove_prepared_copy(source)`.
   - `Game::push_spell_to_stack`: read `let prepared_source = self.preparation_source(object);` before moving `object` from Exile to Stack; after `move_object_with_entry`, if `Some(source)`, call `self.unprepare_inset(source)` (CR 722.3b: casting the copy unprepares its permanent immediately, including when the spell is later countered; rollback restores `state.effects` if casting is aborted before commit).

3. **Phasing out & phasing in (`managym/src/flow/effects.rs`):**
   - In `record_continuous` (`for object in phased_out`): call `self.remove_prepared_copy(object)` beside `self.remove_permanent_from_combat(id)` so the exiled copy ceases to exist immediately on both direct and indirect (attachment) phase-out.
   - In `Game::phase_in`, after its existing `self.refresh_control()`: `for object in phasing_in { if self.is_prepared(object) { self.create_prepared_copy(object) } }`. `phase_in` already owns the set of permanents phasing in, direct and attached (CR 702.26a), and the copy is made under the controller that refresh settled.
   - `end_effects` stays a record filter and gains nothing. No card phases a permanent in by a duration: Teferi's Protection, the only producer, records `Indefinite` ("Phasing in ends the record, not a duration"). Six tests use a bounded `PhasedOut` as a shortcut; none involves a prepared permanent, and new tests here phase out with `Indefinite`.

4. **Condition check (`managym/src/flow/statics.rs`):**
   - `Condition::SourceUnprepared` reads `!self.is_prepared(p.object)` instead of `self.prepared_copy(p.object).is_none()`.
   - `grant_player`, `preparation_source` and the SBA at `sba.rs:365` do not change. The lifecycle verbs own the copy: no exiled prepared copy exists while its permanent is phased out or unprepared, so there is no grant for a permission check to refuse. The SBA keeps its one job, removing the copy after its source leaves the battlefield.

5. **Docs (edited in place: `docs/engine.md`):** describes the designation (`Modification::Prepared`) and the exiled copy as two things, what ends the designation (cast, unprepare, leaving), what removes only the copy (phasing out), phasing in remaking the copy from current copiable values (with the Goblin Glasswright -> Quill-Blade Laureate and Gray Ogre examples), and Skycoach Waypoint / FRA upkeep triggers checking unprepared status.

## Boundaries & security

- **Public API & checkpoints:** zero changes to `managym/__init__.pyi`, `tests/public_api.json`, v11 tensor column layouts, `FactKind`, `ObjectNode`, or `size_of::<Permanent>()` (`<= 168`). `Modification::Prepared` uses the open-ended shared-effect vocabulary (`runtime_tokens()`).
- **Performance & digests:** `bench_search`, `bench_steps`, and Academy fixtures contain no prepared permanents, so their digests and hot loops are untouched. `layer(&Modification::Prepared)` is `None`, and `phase_in` already returns early unless something is phased out.
- **Security:** pure deterministic local rules state; no auth, secrets, outbound data, or untrusted input. `lf security-review` is not needed.

## What goes

- Remove `#[ignore = "MTG-763: phasing leaves the original prepared copy in exile"]` on `prepared_designation_remakes_the_current_inset_when_phasing_in` in `managym/cards/tests/cards/sos.rs`.
- Remove the assumption that "is prepared" equals `prepared_copy(source).is_some()` in `prepare_inset`, `unprepare_inset` and `Condition::SourceUnprepared`.
- **Exclusions:** MTG-764 (`copying_a_prepare_spell_preserves_its_rules_identity` in `managym/cards/tests/cards/sos.rs`) stays ignored under its own Task.

## Passes

### Pass 1: Separate prepared designation from exiled copy and hook phasing

Implement the full change coherently in one pass:

1. Add `Modification::Prepared` across `managym/state/src/effect.rs`, `managym/src/flow/mana/profile.rs`, `managym/src/agent/observation.rs`, `managym/src/agent/ability_description.rs`, `managym/src/agent/record_vocabulary.rs`, and `managym/cards/tests/cards/observability.rs`.
2. Split `is_prepared` / `prepare_inset` / `unprepare_inset` / `create_prepared_copy` / `remove_prepared_copy` in `managym/src/flow/zones.rs`, unprepare on cast in `push_spell_to_stack`, and update `Condition::SourceUnprepared` in `managym/src/flow/statics.rs`.
3. Hook phase-out (`record_continuous`) and phase-in (`phase_in`) in `managym/src/flow/effects.rs`; confirm `docs/engine.md` stays aligned with the implementation.
4. Un-ignore `prepared_designation_remakes_the_current_inset_when_phasing_in` in `managym/cards/tests/cards/sos.rs` and add directed regression tests covering:
   - Casting the recreated `Twofold Intent` works and unprepares the permanent so a second phase cycle creates nothing.
   - A permanent unprepared before phasing out (via `Effect::Unprepare` or via casting + countering its copy) creates nothing on phase-in.
   - A prepared permanent copying a card without a prepare spell (e.g., `Gray Ogre`) creates nothing while that copy holds, and recreates its printed inset if an `EndOfTurn` copy expires before phase-in.
   - A cast of the prepared copy that is abandoned before it commits leaves the permanent prepared with its copy back in exile (this checks the rollback the cast hook relies on; if no such abort path is reachable, say so in the test module and drop the case).
   - Two prepared permanents phasing out and back in together (via `Teferi's Protection`) recreate independent copies with exact source identity.
   - A prepared permanent that changes controller recreates its inset under its current controller on phase-in.
   - Observation, v11 encoding, and Scene projection distinguish a phased-out prepared permanent from a phased-out unprepared permanent and pass `missing_program_tokens`.
5. Validate:
   - `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`
   - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --ignore-default-filter -p managym-cards --test sos --test observability --test-threads 2`
   - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --ignore-default-filter -p managym-engine --lib prepared --test-threads 2`
   - `uv run --no-sync python scripts/verify_plan.py run` (which covers focused Rust checks, dev extension rebuild, and Python effect-vocabulary/admission/snapshot tests).

## Shared mechanisms

**Prepared designation and its exiled copy (CR 722.3).** Two facts: the permanent is prepared (a `Modification::Prepared` record), and a copy of its prepare spell sits in exile (a `SpellCopy` with a `PlayKeyword::Prepared` grant naming the permanent). The record is the only authority for "is prepared"; the grant only links a copy to its permanent.

- XMage (`PermanentImpl`): `prepared` flag plus `preparedSpellCopyId`; `phaseOut` calls `removePreparedCopy` at once, `phaseIn` calls `createPreparedCopy`, and a prepared permanent whose current values have no prepare spell stays prepared with no copy. This plan matches it, with the flag held as a record so observations and departure cleanup come from existing paths.
- Phase (`tests/integration/prepared_linked_copy_sba.rs`, `hostile_phased_out_source_releases_the_copy_and_cannot_cast`): `prepared` on the object survives phasing; the copy goes at the next state-based check, not at phase-out. The difference is not observable here: no player acts between Teferi's Protection resolving and that check.
- Forge (`Card.preparedEffect`): the designation is an effect object that remembers the copy; `setPrepared(null)` makes the copy cease to exist. Its phasing path was not read.
- Rule numbers: this repository's pinned CR 2026-11-06 ledgers (`managym/tests/fixtures/cr_examples.jsonl` and `external_scenarios.jsonl`) cite `723.3a-d` for Prepare (older XMage/Phase code cites `722.3a-c`, and `managym/state/src/ability.rs` cites `723.1` for ending the turn). Use `723.3` if citing the pinned 2026-11-06 edition in code comments.
- Directed test: `prepared_designation_remakes_the_current_inset_when_phasing_in` (`managym/cards/tests/cards/sos.rs`).

## Deferred findings

- A bounded `PhasedOut` (`EndOfTurn`, `UntilYourNextTurn`) exists only in six tests (`sba.rs`, `statics.rs`, `functioning_abilities.rs`, `state_edit/tests.rs`, `cards/tests/cards/{vow,c17}.rs`). Phasing in by expiry skips `phase_in` and so skips whatever phasing in owns. Making phase-out `Indefinite`-only is six test edits and one `debug_assert!`; this diff does not edit that mechanism.
