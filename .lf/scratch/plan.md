# MTG-763: Recreate prepared insets when permanents phase in

## Outcome & demo

When a prepared permanent phases out, its associated exiled spell copy ceases to exist immediately while the permanent retains its prepared designation (CR 723.3c, CR 702.26d). When that permanent phases back in, its current controller creates a fresh copy of its current copiable prepare spell in exile, linked to that exact permanent appearance (CR 723.3c).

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
   - `Game::is_prepared(&self, source: ObjectId) -> bool`: true iff `self.lookup_current_permanent(source).is_ok()` and `self.state.effects.on(source).any(|e| e.modification == Modification::Prepared)`.
   - `Game::create_prepared_copy(&mut self, source: ObjectId) -> bool`: reads `self.copiable_object(source)` (layer-1 copy values included, preserving CR 723.3c / Croaking Counterpart behavior), returns `false` if no `InsetSpell::Prepared`, otherwise creates the exiled `SpellCopy` under the permanent's current `controller`, records `capture_object_move`, and grants the `PlayKeyword::Prepared` `PlayGrant` bound to exact `source`.
   - `Game::remove_prepared_copy(&mut self, source: ObjectId)`: removes any live `prepared_copy(source)` from exile with `capture_object_move` and drops `PlayKeyword::Prepared` grants for `source`, keeping `Modification::Prepared`.
   - `Game::prepare_inset(&mut self, source: ObjectId)`: requires live, non-phased-out permanent, `!self.is_prepared(source)`, and `InsetSpell::Prepared` on `self.copiable_object(source)`. Records `Modification::Prepared` (`Indefinite`, `source: None`) via `apply_continuous`, then calls `create_prepared_copy(source)`.
   - `Game::unprepare_inset(&mut self, source: ObjectId)`: ends `Modification::Prepared` on `source` via `end_effects` and calls `remove_prepared_copy(source)`.
   - `Game::recreate_prepared_inset(&mut self, source: ObjectId)`: if `self.is_prepared(source)` and `self.prepared_copy(source).is_none()` and the permanent is live and `!self.is_phased_out(id)`, calls `create_prepared_copy(source)`.
   - `Game::push_spell_to_stack`: read `let prepared_source = self.preparation_source(object);` before moving `object` from Exile to Stack; after `move_object_with_entry`, if `Some(source)`, call `self.unprepare_inset(source)` (CR 723.3b: casting the copy unprepares its permanent immediately, including when the spell is later countered; rollback restores `state.effects` if casting is aborted before commit).

3. **Phasing out & phasing in (`managym/src/flow/effects.rs`):**
   - In `record_continuous` (`for object in phased_out`): call `self.remove_prepared_copy(object)` beside `self.remove_permanent_from_combat(id)` so the exiled copy ceases to exist immediately on both direct and indirect (attachment) phase-out.
   - In `end_effects`: when `self.state.effects.any_phased_out()` and any ended record has `Modification::PhasedOut` on `Affected::Object(object)`, collect those `object`s before `retain`, then after `retain` refresh control (`self.refresh_control()`) and call `self.recreate_prepared_inset(object)` for each phased-in object. This unifies untap `phase_in` (CR 702.26a) with any duration-bounded `PhasedOut` expiry (`EndOfTurn`, `UntilYourNextTurn`, `WhileSourceOnBattlefield`), always running after control refresh so the recreated copy belongs to the permanent's current controller.

4. **Permission, SBA & condition checks (`managym/src/flow/cast_permission.rs`, `managym/src/flow/statics.rs`):**
   - In `Game::grant_player`: for a `PlayKeyword::Prepared` grant (`PlayDuration::WhileSourceOnBattlefield`), return `None` if `self.is_phased_out(id)` or `!self.is_prepared(source)`. This also gates `preparation_source` (which reads `play_grants_on`) and SBA cleanup (`sba.rs:365`), ensuring a phased-out or unprepared permanent can never expose or sustain an exiled prepared copy.
   - In `statics.rs` (`Condition::SourceUnprepared`): read `!self.is_prepared(p.object)` instead of `self.prepared_copy(p.object).is_none()`.

## Boundaries & security

- **Public API & checkpoints:** zero changes to `managym/__init__.pyi`, `tests/public_api.json`, v11 tensor column layouts, `FactKind`, `ObjectNode`, or `size_of::<Permanent>()` (`<= 168`). `Modification::Prepared` uses the open-ended shared-effect vocabulary (`runtime_tokens()`).
- **Performance & digests:** `bench_search`, `bench_steps`, and Academy fixtures contain no prepared permanents, so their digests and hot loops are untouched. `layer(&Modification::Prepared)` is `None`, and `end_effects` only inspects `PhasedOut` when `self.state.effects.any_phased_out()` is true.
- **Security:** pure deterministic local rules state; no auth, secrets, outbound data, or untrusted input. `lf security-review` is not needed.

## What goes

- Remove `#[ignore = "MTG-763: phasing leaves the original prepared copy in exile"]` on `prepared_designation_remakes_the_current_inset_when_phasing_in` in `managym/cards/tests/cards/sos.rs`.
- Remove the assumption that "is prepared" equals `prepared_copy(source).is_some()` in `prepare_inset`, `unprepare_inset`, `Condition::SourceUnprepared`, and `grant_player`.
- **Exclusions:** MTG-764 (`copying_a_prepare_spell_preserves_its_rules_identity` in `managym/cards/tests/cards/sos.rs`) stays ignored under its own Task.

## Passes

### Pass 1: Separate prepared designation from exiled copy and hook phasing

Implement the full change coherently in one pass:

1. Add `Modification::Prepared` across `managym/state/src/effect.rs`, `managym/src/flow/mana/profile.rs`, `managym/src/agent/observation.rs`, `managym/src/agent/ability_description.rs`, `managym/src/agent/record_vocabulary.rs`, and `managym/cards/tests/cards/observability.rs`.
2. Split `prepare_inset` / `unprepare_inset` / `create_prepared_copy` / `remove_prepared_copy` / `recreate_prepared_inset` / `is_prepared` in `managym/src/flow/zones.rs`, unprepare on cast in `push_spell_to_stack`, update `Condition::SourceUnprepared` in `managym/src/flow/statics.rs`, and gate `PlayKeyword::Prepared` in `managym/src/flow/cast_permission.rs`.
3. Hook phase-out (`record_continuous`) and phase-in (`end_effects` / `phase_in`) in `managym/src/flow/effects.rs`.
4. Un-ignore `prepared_designation_remakes_the_current_inset_when_phasing_in` in `managym/cards/tests/cards/sos.rs` and add directed regression tests covering:
   - Casting the recreated `Twofold Intent` works and unprepares the permanent so a second phase cycle creates nothing.
   - A permanent unprepared before phasing out (via `Effect::Unprepare` or via casting + countering its copy) creates nothing on phase-in.
   - A prepared permanent copying a card without a prepare spell (e.g., `Gray Ogre`) creates nothing while that copy holds, and recreates its printed inset if an `EndOfTurn` copy expires before phase-in.
   - Two prepared permanents phasing out and back in together (via `Teferi's Protection`) recreate independent copies with exact source identity.
   - A prepared permanent that changes controller recreates its inset under its current controller on phase-in.
   - Observation, v11 encoding, and Scene projection distinguish a phased-out prepared permanent from a phased-out unprepared permanent and pass `missing_program_tokens`.
5. Validate:
   - `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`
   - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --ignore-default-filter -p managym-cards --test sos --test observability --test-threads 2`
   - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --ignore-default-filter -p managym-engine --lib prepared --test-threads 2`
   - `uv run --no-sync python scripts/verify_plan.py run` (which covers focused Rust checks, dev extension rebuild, and Python effect-vocabulary/admission/snapshot tests).
