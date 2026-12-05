# MTG-625 — Preserve triggered ability identity through placement and resolution

## Outcome & demo

Triggered abilities carry their true provenance—acquired definition (`inherited_from`), ability slot (`ability_index`), event (`TriggerEvent`), and any departed spell copy data (`departed_spell`)—through firing, placement, the stack, copies, and suspended resolution. Mode selection moves out of `Effect` into `TriggerProgram`, making an unresolved modal choice unrepresentable in the resolver.

**User-visible / shared-observation outcomes:**
- **Koh, the Face Stealer** keeps its own source object, face name, and controller while each inherited trigger carries `inherited_from`, its nonzero donor `ability_index`, and its donor `TriggerCondition` (never slot `0`, never `"delayed ability"`, never leaking `inherited_from` onto Koh's own printed triggers).
- **Resolution counts** (`ability_resolutions_this_turn`) distinguish printed vs acquired triggers and distinct grant clocks/slots, so Koh resolving `South Pole Voyager` and `Venom Connoisseur` (or two distinct slots) never merges counts.
- **`trigger_damage`** reads the trigger rule's own `TriggerCondition` rather than consulting Koh's printed face, so Koh inheriting `Olivia's Attendants` or `Cecil, Dark Knight` projects the dealt damage amount.
- **Cityscape Leveler** (and all `YouCastThis` cast triggers) fire as printed triggers with `TriggerCondition::YouCastThis`—reading `"Cityscape Leveler — When you cast this spell: …"`—while genuinely delayed triggers (Unearth end-step exile, earthbend return, Teach by Example) read `"delayed ability"` and reflexive/unknown-timing triggers (`WhenYouDo`, replacement reflexives) use neutral effect wording (`"<Name> — <effects>"`).
- **Departed spell copy data** moves off `SpellLki` onto `PendingTrigger`, `TriggeredAbilityOnStack`, and `EffectFrame`, dropping automatically when the referring trigger resolves, is countered, or is exiled (`exile_stack`), while `SpellLki` keeps ordinary spell history including mana spent.

**Headless acceptance demo:**
```bash
# 1. Targeted debug Rust tests for Koh identity/slots/counts/damage, Leveler cast vs delayed wording,
#    TriggerProgram modal placement, and Ward + Teach by Example copy ownership:
CARGO_BUILD_JOBS=2 cargo nextest run --locked --profile ci --ignore-default-filter \
  -p managym --test rules_tests --test-threads 2 \
  -E 'test(cr_603) | test(match_state_hash)'
CARGO_BUILD_JOBS=2 cargo nextest run --locked --profile ci --ignore-default-filter \
  -p managym-cards --test tla --test bro --test stx --test-threads 2 \
  -E 'test(koh_the_face_stealer) | test(cityscape_leveler) | test(ward_)'

# 2. Rebuild extension, then verify hashed token renames + champion vocabulary + pinned v11 pilot:
uv run --no-sync python -m pytest tests/model/test_checkpoint_binding.py tests/model/test_pinned_pilot.py
```

---

## Source of truth & affected surfaces

### 1. Trigger program shape (`managym/state/src/ability.rs`)
- **`TriggerProgram`** (canonical program of every triggered ability):
  ```rust
  #[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
  pub enum TriggerProgram {
      Effects(Vec<Effect>),
      Modes(Modes),
  }
  ```
- **`Ability::Triggered`**: `{ condition: TriggerCondition, #[serde(skip_serializing_if = "Option::is_none")] intervening_if: Option<Condition>, program: TriggerProgram }`. Mode selection is type-excluded from `Effect`.
- **Delayed & reflexive producers**: `Effect::CreateDelayedTrigger { ..., program: TriggerProgram }`, `Effect::WhenYouDo { x, program: TriggerProgram }`, and `DelayedEffects` (wrapping `TriggerProgram` + its `ProgramProjection`) adopt `TriggerProgram`.
- **Unified projected & catalog shape (`TriggerRuleBody`)**:
  ```rust
  #[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
  pub struct TriggerRuleBody {
      #[serde(skip_serializing_if = "Option::is_none")]
      pub intervening_if: Option<Condition>,
      pub program: TriggerProgram,
  }
  ```
  - **Evaluation**: `TriggerRuleBody` keeps `intervening_if` beside `program: TriggerProgram` with the exact same field and variant names as `Ability::Triggered` in catalog observations. Using it for `TriggerRule::shown(chosen_modes)`, `ProgramProjection::of_trigger`, `DelayedEffects`, and `Scene` trigger nodes removes the synthetic `Effect::If { condition, then, otherwise: [] }` wrapper previously invented for projected triggers, and lets unchosen modal triggers project cleanly without `Effect::TriggerModes`.
  - Non-trigger programs (multi-mode spells, activated abilities, and already-resolving `EffectFrame.program` where `intervening_if` and modes have already settled per CR 603.4 / 700.2b) stay `Vec<Effect>` / `&[Effect]` via `ProgramProjection::of`.
- **Token vocabulary & renames**:
  - `managym/src/cards/token_renames.rs`: map `(Variant, "Effect::TriggerModes", Some("TriggerProgram::Modes"))` and `(Structure, "/Effect::TriggerModes", Some("/TriggerProgram::Modes"))`. `Field("effects")` remains live on `Effect::TargetClause`, `Effect::ForPlayer`, `Effect::If`, `ActivatedAbilityDefinition`, and `SpellProgram`.
  - `managym/src/agent/record_vocabulary.rs`: register `TriggerRuleBody` (both `Effects` and `Modes` with `intervening_if: Some(...)`) so all runtime projected trigger tokens pass the debug vocabulary guard (`TokenWriter::into_rules_tokens`).
  - `managym/cards/tests/cards/observability.rs` & `definitions.rs`: remove `Effect::TriggerModes` witness, add `TriggerProgram` observability checks, and classify `"program"` as `Needs::RESOLUTION` and `("Modes", "up_to")` as `Needs::default()`.

### 2. Trigger identity & event provenance
- **Carriers** (source object and controller stay on the permanent/spell—e.g. Koh):
  - `EffectiveTrigger` (`state/src/ability.rs`): add `#[serde(skip)] pub inherited_from: Option<CardDefId>`. Populated with `Some(donor_def)` in `layers.rs::Operation::Inherit`; `None` on printed/static/continuous grants.
  - `TriggerEvent` (`state/src/ability.rs`): `enum TriggerEvent { Condition(TriggerCondition), Delayed }`.
  - `TriggerRuleEvent<'a>`: `Condition(&'a TriggerCondition) | Delayed | Unknown`.
  - `PendingTrigger` (`src/flow/trigger.rs`) & `TriggeredAbilityOnStack` (`state/src/stack_object.rs`):
    - `ability_index`: `grant.ability_index` (fixing `triggers.rs:1256`, which hardcoded `0`).
    - `#[serde(skip_serializing_if = "Option::is_none")] pub inherited_from: Option<CardDefId>`
    - `#[serde(skip_serializing_if = "Option::is_none")] pub event: Option<Box<TriggerEvent>>`
    - `pub inline_program: Option<TriggerProgram>` (replacing `inline_effects`)
    - `#[serde(skip_serializing_if = "Option::is_none")] pub departed_spell: Option<Arc<CopiableSpell>>`
  - **Copies** (`retarget.rs::prepare_copy`): cloning `TriggeredAbilityOnStack` preserves `inherited_from`, `ability_index`, `event`, `inline_program`, `intervening_if`, `acquired`, and `departed_spell` automatically.
  - **Suspended resolution** (`EffectFrame` in `src/flow/decision.rs`): receives `inherited_from: triggered.inherited_from`, `ability` & `ability_face` for both printed and inherited triggers (`inherited_from.or_else(|| printed_face)`), and `departed_spell: triggered.departed_spell.clone()`.
- **Producers**:
  - `check_triggers_for_event` & `check_state_triggers`: `TriggerAbility::Granted(slot)` constructs `PendingTrigger::new(id, controller, identity, grant.ability_index).with_grant(grant)`, copying `inherited_from`, `acquired`, `program`, `inline_program`, `intervening_if`, and `event: Some(Box::new(TriggerEvent::Condition(condition.clone())))`.
  - `cast_triggers` (`YouCastThis`, e.g. Cityscape Leveler): enqueue a printed `PendingTrigger::new(id, caster, source, ability_index)` (checking `intervening_if` if present) instead of `enqueue_inline_trigger`.
  - `cast_triggers` (replicate): `event = Some(Box::new(TriggerEvent::Condition(TriggerCondition::YouCastThis)))`, `program = true`.
  - `cast_triggers` (mana-spend copy trigger) & `fire_delayed_trigger`: `event = Some(Box::new(TriggerEvent::Delayed))`, `program = true`.
  - Reflexive / unknown-timing triggers (`Effect::WhenYouDo`, `PreventedCounterRemoval`, `ReflexiveTrigger` from `ExileIfWouldDie`): `event = None`, `program = true`.
- **Reader audit (which identity each consumer needs)**:
  - **Catalog joins** (`pending_trigger_program`, `stacked_trigger_program`, `catalog_join_misses`):
    - Printed (`inline_program.is_none()`): join `(source_definition_id, ability_index)` against `source_face`; project `TriggerRuleBody` if catalog differs or modal `chosen_modes.len() != 1`.
    - Inherited (`inherited_from == Some(donor)` and `!trigger.program`): join `(donor, ability_index)` against `default_content_pack().definition(donor)`; project `TriggerRuleBody` if catalog differs or modal `chosen_modes.len() != 1`.
    - Non-catalog inline (`trigger.program == true`): always project `TriggerRuleBody`.
    - `ContinuationFrame` (`continuation.rs`): set `frame.inherited_from` on `WAITING_TRIGGER`, `PLACING_TRIGGER`, `TRIGGERED_ABILITY`, and `RESOLUTION` frames from the trigger/frame's own `inherited_from` (never from `source_lki.inherited_from`, preventing leakage onto Koh's printed triggers).
  - **Resolution-count key** (`turn.rs`, `resolution.rs`, `observation.rs`, `hash.rs`, `interchangeable.rs`):
    - Replace `BTreeMap<OnceEachTurnKey, u32>` with `BTreeMap<TriggerResolutionKey, u32>` where `TriggerResolutionKey` is `Printed(ObjectId, CardDefId, usize) | Acquired(ObjectId, GrantClock)`.
    - `TriggeredAbilityOnStack::resolution_key()` yields `Acquired(source, GrantClock { grant, ability_index })` when `acquired.is_some()`, else `Printed(source, source_definition_id, ability_index)`.
    - `PermanentData.ability_resolutions` ranges over `Printed(permanent.object, face, ..)`; `StackObjectData.ability_resolutions` looks up `a.resolution_key()`.
    - `CanonicalTurn` (`hash.rs`) keeps printed entries in `ability_resolutions_this_turn` (unchanged format) and writes acquired entries to `#[serde(skip_serializing_if = "Vec::is_empty")] acquired_ability_resolutions`.
  - **`trigger_damage`** (`continuation.rs`): change signature to `trigger_damage(event: Option<&TriggerCondition>, amount: i32) -> i32`, reading `TriggerRule::condition()` on both pending and stacked triggers—never consulting the source face.
  - **`copiable_ability`** (`resolution.rs:1399`): build `CopyException::GrantTriggered` from the trigger's own rule + `TriggerCondition` (rather than indexing `stacked_trigger_face(&triggered).abilities[index]`, which reads Koh's face for an inherited trigger).
  - **Descriptions** (`ability_description.rs`): `TriggerRuleEvent::Condition(c)` formats `"{name} — {event}{intervening}: {program}"`; `TriggerRuleEvent::Delayed` formats `"{name} — delayed ability{intervening}: {program}"`; `TriggerRuleEvent::Unknown` uses neutral effect wording (`"{name} — {program}"` or `"{name} — if {cond}: {program}"`, never `"delayed ability"`).
  - **Scene** (`scene/choices.rs`, `scene/instructions.rs`, `scene/mod.rs`, `scene/delayed.rs`): `Instructions::trigger(&TriggerProgram, &[usize])` replaces matching `Effect::TriggerModes`; trigger nodes project `TriggerRuleBody` tokens while keeping the source edge on Koh.
  - **Coverage** (`ability_coverage.rs`): unchanged for acquired triggers (`coverage_grant`), and cast triggers now automatically count under `printed_trigger_key(source_definition_id, ability_index)`.
  - **Absent / error states**: `TriggerRuleEvent::Unknown` renders neutral wording and contributes `trigger_damage = 0`. A trigger with `inherited_from: None` and `inline_program: Some(_)` never guesses a catalog slot on the source face. `Effect::TriggerModes` cannot exist, so no runtime panic/recovery path is needed (worker panic policy remains in MTG-413).

### 3. Departed spell copy data ownership (MTG-683 follow-up)
- **Write point** (`src/flow/zones.rs` when `StackObject::Spell(spell)` leaves the stack): lazily build one `Arc<CopiableSpell>` (with `spent: spell.spent.without_mana()` and `values: self.copiable_values(spell.object)`) only if at least one waiting (`unplaced_triggers_mut`) or stacked (`stacked_triggers_mut`) trigger has `context == Some(Target::StackSpell(spell.object))`, and store `Arc::clone` in `trigger.departed_spell`.
- **Readers**:
  - `retarget.rs` (`prepare_copy`, `choose_copy_targets`, `publish_spell_copies`, `legal_spell_copy_targets`): accept `departed: Option<&CopiableSpell>` supplied by the resolving `EffectFrame` (falling back to the resolving `TriggeredAbilityOnStack` if the spell departed during this resolution, and reading `suspended.frame` in `Decision::OrderSpellCopies`).
  - `effect_execution.rs`: `spell_lki` projects ordinary `SpellLki` history (`definition_id`, `mana_value`, `colors`, `spent`, `profile`); a sibling `copiable_spell(&CopiableSpell)` helper projects `X`, `last known kicker`, modes, division, target clauses, and targets from `PendingTrigger.departed_spell`, `TriggeredAbilityOnStack.departed_spell`, and `EffectFrame.departed_spell`.
  - `interchangeable.rs`: walk `departed_spell` inside `walk_pending_trigger`, `walk_triggered_ability`, and `walk_effect_frame` instead of scanning `spell_lki`.
- **Ordinary spell history**: `SpellLki` retains `object`, `definition_id`, `controller`, `profile`, `mana_value`, `spent`, and `colors` unchanged.

---

## Boundaries & security

- **Inline footprint ceilings** (`managym/src/flow/game.rs:1410`): `Object <= 40`, `Permanent <= 168`, `GameState <= 4096`, `TrackedState <= 4136`, `Game <= 5248`, `DerivedCache <= 112`. All new fields live on heap-backed `Vec` elements (`PendingTrigger`, `TriggeredAbilityOnStack`) or `Option<Box<SuspendedDecision>>` (`EffectFrame`), and `SpellLki` shrinks by 8 bytes, so inline `GameState`/`Game` size does not grow.
- **Clone / hot-path budget**: `departed_spell` is `Option<Arc<CopiableSpell>>` (zero allocation unless a trigger actually references a departing spell; `Arc::clone` on forks/copies). `event` on `PendingTrigger` / `TriggeredAbilityOnStack` is `Option<Box<TriggerEvent>>` (8 bytes inline; `None` for every printed trigger). Removing `trigger_names_spell` and the `remove_stack_ability` / `exile_stack` release scans eliminates linear scans on every trigger removal and stack exile.
- **Canonical state & Engine Budget**: renaming `inline_effects` → `inline_program`, storing `TriggerProgram` in `DelayedEffects`, and moving `CopiableSpell` onto triggers will change canonical state digests on traces that snapshot waiting/stacked inline triggers or departed spell copies; verify all frozen semantic replay digests and record Engine Budget / pinned v11 pilot updates with explicit reasons if digests/probabilities move.
- **Security**: pure deterministic rules-engine and observation refactor—no auth, secrets, outbound network, or untrusted external inputs. `lf security-review` is not needed.

---

## What goes

Deleted in this change:
- `Effect::TriggerModes(Modes)` (`managym/state/src/ability.rs`) and its `unreachable!("trigger modes are chosen at placement")` arm in `managym/src/flow/resolution.rs`.
- `Effect::contains_trigger_modes` (`managym/state/src/ability.rs`) and the `debug_assert!` calling it in `managym/src/flow/triggers.rs`.
- `TriggerModes` branches in `managym/src/scene/instructions.rs`, `managym/src/agent/ability_description.rs`, `managym/src/agent/heuristic/knowledge.rs`, `managym/cards/tests/cards/observability.rs`, `managym/cards/tests/cards/definitions.rs`, and the `TriggerModes`-placement JSON lint in `managym/tests/rules/cr_603_triggers.rs` (the `TargetClause` lint stays).
- `granted_event` (`managym/src/flow/triggers.rs`) and `ObjectLki::granted_trigger` (`managym/state/src/game_object.rs`).
- `SpellLki.copiable` (`managym/state/src/stack_object.rs`), `GameState::trigger_names_spell` (`managym/src/flow/triggers.rs`), the capture branch in `managym/src/flow/zones.rs`, the release scan in `remove_stack_ability` (`managym/src/flow/zones.rs`), the release loop in `exile_stack` (`managym/src/flow/resolution.rs`), and the `spell_lki` copiable scan in `managym/src/flow/interchangeable.rs`.

Explicitly excluded:
- Worker panic recovery policy (tracked separately by MTG-413).
- Public Python API changes (`manabot` published modules and `managym/__init__.pyi` stay unchanged).
- `ObjectLki.inherited_from` (retained for departed-permanent LKI inspection in `effect_execution.rs`).

---

## Passes

### Pass 1 — `TriggerProgram`, `TriggerRuleBody`, modal cards, and token vocabulary (highest risk first)
1. Add `TriggerProgram` and `TriggerRuleBody` to `managym/state/src/ability.rs`; remove `Effect::TriggerModes` and `Effect::contains_trigger_modes`; update `Ability::Triggered`, `Effect::CreateDelayedTrigger`, `Effect::WhenYouDo`, `TriggerRule`, `DelayedEffects`, `PendingTrigger.inline_program`, and `TriggeredAbilityOnStack.inline_program`.
2. Convert all modal cards (~26 cards + `Cemetery Desecrator`), delayed/reflexive producers, and `Ability::Triggered` definitions across `managym/cards/src/` and test fixtures; add concise constructors (`Ability::triggered`, `Ability::triggered_if`, `Ability::modal`) where helpful.
3. Project trigger programs with `TriggerRuleBody` in `ProgramProjection::of_trigger`, `DelayedEffects`, `ContinuationFrame`, and `Scene` (`scene/instructions.rs`, `scene/choices.rs`, `scene/mod.rs`, `scene/delayed.rs`).
4. Update `record_vocabulary.rs`, `token_renames.rs`, `observability.rs`, `definitions.rs`, and `cr_603_triggers.rs`.
5. Build the extension and verify `test_checkpoint_binding.py` (champion vocabulary) and `test_pinned_pilot.py` (recording updated v11 pilot expectations with `scripts/pinned_pilot.py record --reason "..."` if Badgermole Cub's tokens shift recorded probabilities > 1e-5).

### Pass 2 — Trigger identity, event provenance, and reader audit
1. Add `inherited_from` to `EffectiveTrigger`, `PendingTrigger`, and `TriggeredAbilityOnStack`; add `TriggerEvent` / `TriggerRuleEvent` and `event: Option<Box<TriggerEvent>>` to `PendingTrigger` and `TriggeredAbilityOnStack`; delete `granted_event` and `ObjectLki::granted_trigger`.
2. Fix `check_triggers_for_event` to pass `grant.ability_index`, populate `inherited_from` in `Operation::Inherit` and `with_grant`, convert `cast_triggers` (`YouCastThis`) to printed `PendingTrigger`s, and tag delayed vs replicate vs reflexive/unknown triggers.
3. Update all audited readers: `ability_description.rs` (neutral wording on `Unknown`, `"delayed ability"` on `Delayed`, condition wording on `Condition`), `continuation.rs` (`inherited_from` on pending + stacked frames, `trigger_damage` reading `TriggerRule::condition()`), `resolution.rs` (`EffectFrame` identity, `copiable_ability`, `catalog_join_misses` for inherited/modal triggers), `turn.rs`/`observation.rs`/`hash.rs`/`interchangeable.rs` (`TriggerResolutionKey`).
4. Add directed regression tests:
   - Koh inheriting a TLA non-modal 2-trigger witness (`Appa, Steadfast Guardian` and/or `Sokka, Bold Boomeranger` / `Fire Lord Azula`) firing slot 1: checks nonzero `ability_index == 1`, `inherited_from`, Koh source/controller, shared observation event label, stack copy, and suspended resolution.
   - Koh inheriting `South Pole Voyager` and `Venom Connoisseur`: verifies independent resolution counts and `stack_object.ability_resolutions`.
   - Koh inheriting `Olivia's Attendants`: verifies `trigger_damage` reports dealt damage rather than consulting Koh's face.
   - `Cityscape Leveler`: verifies `"When you cast this spell"` cast-trigger label, a genuinely delayed trigger (`"delayed ability"`, e.g. Unearth end-step exile), and a reflexive/unknown-timing trigger using neutral wording without `"delayed ability"`.

### Pass 3 — Departed spell copy ownership on triggers (MTG-683 follow-up)
1. Add `departed_spell: Option<Arc<CopiableSpell>>` to `PendingTrigger`, `TriggeredAbilityOnStack`, and `EffectFrame`; attach it lazily in `zones.rs` when a spell leaves the stack to every matching waiting/stacked trigger.
2. Move copy readers (`retarget.rs`, `resolution.rs`, `decision.rs::OrderSpellCopies`), effect-projection readers (`effect_execution.rs`), and `interchangeable.rs` onto trigger/frame-owned `departed_spell`.
3. Remove `SpellLki.copiable`, `trigger_names_spell`, and the `remove_stack_ability` / `exile_stack` release scans while keeping ordinary spell history in `SpellLki`.
4. Update `stx.rs` (preserving Ward + Teach by Example + Sundial + Forest payment grouping) and `match_state_hash_tests.rs`.

### Pass 4 — Full validation & hygiene
1. Run `cargo fmt --manifest-path managym/Cargo.toml --all`, `cargo check -p managym --features python`, and atomic `.so` rebuild.
2. Run debug Rust suites (`rules_tests`, affected card roots, `observability`, `definitions`, `match_state_hash_tests`, `game.rs` `size_of` checks) and Python checks (`test_pinned_pilot.py`, `test_checkpoint_binding.py`, `test_public_api_contract.py`, `scripts/verify_plan.py run`).
3. Verify frozen semantic replay digests and Academy fixtures; record any expected canonical-state or pilot updates cleanly with reasons.
