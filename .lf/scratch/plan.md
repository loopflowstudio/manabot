# MTG-625 — Preserve triggered ability identity through placement and resolution

## Outcome & demo

Triggered abilities carry their true provenance—acquired definition (`inherited_from`), ability slot (`ability_index`), event (`TriggerEvent`), and any departed spell copy data (`departed_spell`)—through firing, placement, the stack, copies, and suspended resolution. Mode selection moves out of `Effect` into `TriggerProgram`, making an unresolved modal choice unrepresentable in the resolver.

**User-visible / shared-observation outcomes:**
- **Koh, the Face Stealer** keeps its own source object, face name, and controller while each inherited trigger carries `inherited_from`, its nonzero donor `ability_index`, and its donor `TriggerCondition` (never slot `0`, never `"delayed ability"`, never leaking `inherited_from` onto Koh's own printed triggers).
- **Per-turn tallies** (`ability_resolutions_this_turn` and `ability_triggers_this_turn`) key on one `AbilityKey` that distinguishes printed from acquired abilities and their slots, so Koh resolving `South Pole Voyager` and `Venom Connoisseur` (or two distinct slots) never merges counts, and Koh inheriting `Earth Kingdom General` is offered its once-each-turn option.
- **`trigger_damage`** reads the trigger rule's own `TriggerCondition` rather than consulting Koh's printed face, so Koh inheriting `Olivia's Attendants` or `Cecil, Dark Knight` projects the dealt damage amount.
- **Cityscape Leveler** (and all `YouCastThis` cast triggers) fire as printed triggers with `TriggerCondition::YouCastThis`—reading `"Cityscape Leveler — When you cast this spell: …"`—while genuinely delayed triggers (Unearth end-step exile, earthbend return, Teach by Example) read `"delayed ability"` and reflexive triggers (CR 603.12: `WhenYouDo`, replacement reflexives) use neutral effect wording (`"<Name> — <effects>"`).
- **Departed spell copy data** moves off `SpellLki` onto `PendingTrigger` and `TriggeredAbilityOnStack` (a resolving frame reads its stack object), dropping automatically when the referring trigger resolves, is countered, or is exiled (`exile_stack`), while `SpellLki` keeps ordinary spell history including mana spent.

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
- **`Ability::Triggered`**: `{ condition: TriggerCondition, #[serde(skip_serializing_if = "Option::is_none")] intervening_if: Option<Condition>, #[serde(rename = "effects")] program: TriggerProgram }`. Mode selection is type-excluded from `Effect`.
- **Serialized shape keeps its spelling.** The token writer (`managym/src/cards/tokens.rs`) emits a token per field and per variant and rejects maps, so a derived `TriggerProgram` under a `program` key would add `program`, `TriggerProgram::Effects` and `/TriggerProgram::Effects` to every triggered ability in the catalog. Instead:
  - every field holding a `TriggerProgram` serializes under its existing key (`effects`);
  - `TriggerProgram` implements `Serialize` by hand: `Effects(v)` is the bare sequence, `Modes(m)` is `serialize_newtype_variant("TriggerProgram", 1, "Modes", m)`;
  - `TriggerRuleBody` with `intervening_if: None` and an `Effects` program serializes as the bare sequence (today's projected stream); any other body serializes as the struct.
  - Result to verify: the token stream of every non-modal triggered ability, and of every projected trigger without an intervening condition, is byte-identical to `origin/main`.
- **Delayed & reflexive producers**: `Effect::CreateDelayedTrigger { ..., program: TriggerProgram }`, `Effect::WhenYouDo { x, program: TriggerProgram }`, and `DelayedEffects` (wrapping `TriggerRuleBody` + its `ProgramProjection`) adopt `TriggerProgram`. `TriggerRule<'a>` borrows `program: &'a TriggerProgram` (replacing `effects: &'a [Effect]`), so `modes()` matches the variant.
- **Unified projected & catalog shape (`TriggerRuleBody`)**:
  ```rust
  #[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
  pub struct TriggerRuleBody {
      #[serde(skip_serializing_if = "Option::is_none")]
      pub intervening_if: Option<Condition>,
      pub program: TriggerProgram,
  }
  ```
  - **One type, not a look-alike**: `InlineTrigger.body` (§2), `DelayedEffects`, `ProgramProjection::of_trigger` and Scene trigger nodes all hold this struct. `Ability::Triggered` keeps its own fields because nesting the body would need serde flatten, which the token writer rejects.
  - **Evaluation**: `TriggerRuleBody` keeps `intervening_if` beside `program: TriggerProgram` with the exact same field and variant names as `Ability::Triggered` in catalog observations. Using it for `TriggerRule::shown(chosen_modes)`, `ProgramProjection::of_trigger`, `DelayedEffects`, and `Scene` trigger nodes removes the synthetic `Effect::If { condition, then, otherwise: [] }` wrapper previously invented for projected triggers, and lets unchosen modal triggers project cleanly without `Effect::TriggerModes`.
  - Non-trigger programs (multi-mode spells, activated abilities, and already-resolving `EffectFrame.program` where `intervening_if` and modes have already settled per CR 603.4 / 700.2b) stay `Vec<Effect>` / `&[Effect]` via `ProgramProjection::of`.
- **Token vocabulary & renames**:
  - `managym/src/cards/token_renames.rs`: map `(Variant, "Effect::TriggerModes", Some("TriggerProgram::Modes"))` and `(Structure, "/Effect::TriggerModes", Some("/TriggerProgram::Modes"))`. `Field("effects")` remains live on `Effect::TargetClause`, `Effect::ForPlayer`, `Effect::If`, `ActivatedAbilityDefinition`, and `SpellProgram`.
  - `managym/src/agent/record_vocabulary.rs`: register `TriggerRuleBody` (both `Effects` and `Modes` with `intervening_if: Some(...)`) so the struct-shaped projections (intervening condition or unchosen modes) pass the debug vocabulary guard (`TokenWriter::into_rules_tokens`).
  - `managym/cards/tests/cards/observability.rs` & `definitions.rs`: remove `Effect::TriggerModes` witness, add `TriggerProgram` observability checks, and classify `("Modes", "up_to")` as `Needs::default()` (the serialized key stays `effects`, already classified).

### 2. Trigger identity & event provenance
- **Carriers** (source object and controller stay on the permanent/spell—e.g. Koh):
  - `EffectiveTrigger` (`state/src/ability.rs`): add `#[serde(skip)] pub inherited_from: Option<CardDefId>`. Populated with `Some(donor_def)` in `layers.rs::Operation::Inherit`; `None` on printed/static/continuous grants.
  - `TriggerEvent` (`state/src/ability.rs`): `enum TriggerEvent { Condition(TriggerCondition), Delayed, Reflexive }` (CR 603.1, 603.7, 603.12). Every producer knows which it is; there is no unknown.
  - `TriggerRuleEvent<'a>`: `Condition(&'a TriggerCondition) | Delayed | Reflexive`, the borrowed view (`TriggerRule.event`, no longer an `Option`).
  - `InlineTrigger { event: TriggerEvent, body: TriggerRuleBody }`: the whole rule of an occurrence that is not a slot on its source's face.
  - `PendingTrigger` (`src/flow/trigger.rs`) & `TriggeredAbilityOnStack` (`state/src/stack_object.rs`):
    - `ability_index`: `grant.ability_index` (fixing `triggers.rs:1256`, which hardcoded `0`).
    - `#[serde(skip_serializing_if = "Option::is_none")] pub inherited_from: Option<CardDefId>`
    - `#[serde(skip_serializing_if = "Option::is_none")] pub inline: Option<Box<InlineTrigger>>`, replacing `inline_effects` and `intervening_if`. `None` means "slot `ability_index` on the source's face", and nothing else.
    - `acquired` and `program: bool` stay: linked-exile pairing reads `acquired`, and `Operation::CatalogTrigger` grants are catalog-joined (`program: false`) with no donor, so `program` is not derivable from `inherited_from`.
    - `#[serde(skip_serializing_if = "Option::is_none")] pub departed_spell: Option<Arc<CopiableSpell>>`
  - **Copies** (`retarget.rs::prepare_copy`): cloning `TriggeredAbilityOnStack` preserves `inherited_from`, `ability_index`, `inline`, `acquired`, and `departed_spell` automatically.
  - **Suspended resolution** (`EffectFrame` in `src/flow/decision.rs`): receives `inherited_from: triggered.inherited_from` and the occurrence's `AbilityKey` (below). `ability_face` keeps its one meaning, the face of the source, and is never the donor definition. The frame holds no `departed_spell` (§3).
- **Producers**:
  - `check_triggers_for_event` & `check_state_triggers`: `TriggerAbility::Granted(slot)` constructs `PendingTrigger::new(id, controller, identity, grant.ability_index).with_grant(grant)`, copying `inherited_from`, `acquired`, `program`, and `inline: Some(Box::new(InlineTrigger { event: TriggerEvent::Condition(condition), body }))` built from the grant's `Ability` in one move.
  - `cast_triggers` (`YouCastThis`, e.g. Cityscape Leveler): enqueue a printed `PendingTrigger::new(id, caster, source, ability_index)` (checking `intervening_if` if present) instead of `enqueue_inline_trigger`.
  - `cast_triggers` (replicate, CR 702.56a): `event: TriggerEvent::Condition(TriggerCondition::YouCastThis)`, `program = true`.
  - `cast_triggers` (mana-spend copy trigger) & `fire_delayed_trigger`: `event: TriggerEvent::Delayed`, `program = true`.
  - Reflexive triggers (`Effect::WhenYouDo`, `PreventedCounterRemoval`, `ReflexiveTrigger` from `ExileIfWouldDie`): `event: TriggerEvent::Reflexive`, `program = true`. `enqueue_inline_trigger` takes the `InlineTrigger`, so no producer can omit the event.
- **Reader audit (which identity each consumer needs)**:
  - **Catalog joins** (`pending_trigger_program`, `stacked_trigger_program`, `catalog_join_misses`):
    - Printed (`inline.is_none()`): join `(source_definition_id, ability_index)` against `source_face`; project `TriggerRuleBody` if catalog differs or modal `chosen_modes.len() != 1`.
    - Inherited (`inherited_from == Some(donor)` and `!trigger.program`): join `(donor, ability_index)` against `default_content_pack().definition(donor)`; project `TriggerRuleBody` if catalog differs or modal `chosen_modes.len() != 1`.
    - Non-catalog inline (`trigger.program == true`): always project `TriggerRuleBody`.
    - `ContinuationFrame` (`continuation.rs`): set `frame.inherited_from` on `WAITING_TRIGGER`, `PLACING_TRIGGER`, `TRIGGERED_ABILITY`, and `RESOLUTION` frames from the trigger/frame's own `inherited_from` (never from `source_lki.inherited_from`, preventing leakage onto Koh's printed triggers).
  - **Per-turn ability key** (`turn.rs`, `resolution.rs`, `decision.rs`, `payment.rs`, `observation.rs`, `hash.rs`, `interchangeable.rs`):
    - One ability is its set plus its slot. Reuse the existing `AbilitySet { Printed(CardDefId) | Acquired(GrantKey) }` (CR 607.1, 607.5; already on `LinkedAbilitySource`): `AbilityKey { source: ObjectId, set: AbilitySet, index: usize }` (deriving `Ord`, fields in that order) replaces `OnceEachTurnKey` in **both** `ability_triggers_this_turn` and `ability_resolutions_this_turn`. No `TriggerResolutionKey`.
    - `TriggeredAbilityOnStack::ability_key() -> Option<AbilityKey>`: `Printed(source_definition_id)` + `ability_index` when `inline.is_none()`; `Acquired(grant)` + `ability_index` when `inline` has `TriggerEvent::Condition` and `acquired.is_some()`; `None` for delayed and reflexive triggers and for unacquired inline programs. A reflexive trigger still copies `frame.acquired` for linked exile but never its parent's key.
    - `EffectFrame` carries that `Option<AbilityKey>` (or derives it by the same function). The resolution count increments it; `Effect::MayOnceEachTurn` and `CastDuringResolution.spends` spend it. Today an inherited `MayOnceEachTurn` reads `frame.ability?` as `None` and silently offers nothing.
    - `PermanentData.ability_resolutions` ranges over the permanent's `Printed(face)` keys; `StackObjectData.ability_resolutions` looks up `a.ability_key()` and is 0 without one (a delayed trigger no longer reports its source's slot-0 count).
    - `CanonicalTurn` (`hash.rs`) keeps printed entries of both maps in their existing fields and format, and writes acquired entries to `#[serde(skip_serializing_if = "Vec::is_empty")]` `acquired_ability_triggers` / `acquired_ability_resolutions`.
    - Not in scope: folding `used_trigger_grants` (the acquired half of once-each-turn *firing*) into the same map. The diff does not touch it.
  - **`trigger_damage`** (`continuation.rs`): change signature to `trigger_damage(event: TriggerRuleEvent<'_>, amount: i32) -> i32`, reading `TriggerRule.event` on both pending and stacked triggers—never consulting the source face.
  - **`copiable_ability`** (`resolution.rs:1399`): build `CopyException::GrantTriggered` from the trigger's own rule + `TriggerCondition` (rather than indexing `stacked_trigger_face(&triggered).abilities[index]`, which reads Koh's face for an inherited trigger).
  - **Descriptions** (`ability_description.rs`): `TriggerRuleEvent::Condition(c)` formats `"{name} — {event}{intervening}: {program}"`; `TriggerRuleEvent::Delayed` formats `"{name} — delayed ability{intervening}: {program}"`; `TriggerRuleEvent::Reflexive` uses neutral effect wording (`"{name} — {program}"` or `"{name} — if {cond}: {program}"`, never `"delayed ability"`).
  - **Scene** (`scene/choices.rs`, `scene/instructions.rs`, `scene/mod.rs`, `scene/delayed.rs`): `Instructions::trigger(&TriggerProgram, &[usize])` replaces matching `Effect::TriggerModes`; trigger nodes project `TriggerRuleBody` tokens while keeping the source edge on Koh.
  - **Coverage** (`ability_coverage.rs`): unchanged for acquired triggers (`coverage_grant`), and cast triggers now automatically count under `printed_trigger_key(source_definition_id, ability_index)`.
  - **Absent / error states**: `TriggerRuleEvent::Reflexive` and `Delayed` contribute `trigger_damage = 0`. A trigger with `inherited_from: None` and `inline: Some(_)` never guesses a catalog slot on the source face. `Effect::TriggerModes` cannot exist, so no runtime panic/recovery path is needed (worker panic policy remains in MTG-413).

### 3. Departed spell copy data ownership (MTG-683 follow-up)
- **Write point** (`src/flow/zones.rs` when `StackObject::Spell(spell)` leaves the stack): lazily build one `Arc<CopiableSpell>` (with `spent: spell.spent.without_mana()` and `values: self.copiable_values(spell.object)`) only if at least one waiting (`unplaced_triggers_mut`) or stacked (`stacked_triggers_mut`) trigger (a resolving ability is still in `stack_objects` until `FrameCompletion::Ability` removes it) has `context == Some(Target::StackSpell(spell.object))`, and store `Arc::clone` in `trigger.departed_spell`.
- **Readers**:
  - `retarget.rs` (`prepare_copy`, `choose_copy_targets`, `publish_spell_copies`, `legal_spell_copy_targets`): accept `departed: Option<&CopiableSpell>` read from the resolving `TriggeredAbilityOnStack`, found through the frame's `FrameCompletion::Ability(id)` (also in `Decision::OrderSpellCopies`). One owner while the frame runs; no frame field and no fallback.
  - `effect_execution.rs`: `spell_lki` projects ordinary `SpellLki` history (`definition_id`, `mana_value`, `colors`, `spent`, `profile`); a sibling `copiable_spell(&CopiableSpell)` helper projects `X`, `last known kicker`, modes, division, target clauses, and targets from `PendingTrigger.departed_spell` and `TriggeredAbilityOnStack.departed_spell` (a resolution frame's view reads its stack object).
  - `interchangeable.rs`: walk `departed_spell` inside `walk_pending_trigger` and `walk_triggered_ability` instead of scanning `spell_lki`.
- **`departed_spell` travels with `context`**: placement (waiting → stacked) and ability copies move both; a reflexive trigger that takes its parent's `context` (`Effect::WhenYouDo`) takes the parent's `departed_spell` too, since no later zone change will write it.
- **Ordinary spell history**: `SpellLki` retains `object`, `definition_id`, `controller`, `profile`, `mana_value`, `spent`, and `colors` unchanged.

---

## Boundaries & security

- **Inline footprint ceilings** (`managym/src/flow/game.rs:1410`): `Object <= 40`, `Permanent <= 168`, `GameState <= 4096`, `TrackedState <= 4136`, `Game <= 5248`, `DerivedCache <= 112`. All new fields live on heap-backed `Vec` elements (`PendingTrigger`, `TriggeredAbilityOnStack`; `inline` is one 8-byte box replacing a 24-byte `Vec` and an 8-byte box) or `Option<Box<SuspendedDecision>>` (`EffectFrame`), and `SpellLki` shrinks by 8 bytes, so inline `GameState`/`Game` size does not grow.
- **Clone / hot-path budget**: `departed_spell` is `Option<Arc<CopiableSpell>>` (zero allocation unless a trigger actually references a departing spell; `Arc::clone` on forks/copies). `inline` on `PendingTrigger` / `TriggeredAbilityOnStack` is `None` for every printed trigger. Removing `trigger_names_spell` and the `remove_stack_ability` / `exile_stack` release scans eliminates linear scans on every trigger removal and stack exile.
- **Canonical state & Engine Budget**: replacing `inline_effects` / `intervening_if` with `inline`, storing `TriggerRuleBody` in `DelayedEffects`, and moving `CopiableSpell` onto triggers will change canonical state digests on traces that snapshot waiting/stacked inline triggers or departed spell copies; verify all frozen semantic replay digests and record Engine Budget updates with explicit reasons if digests move. The pinned v11 pilot is expected to pass unchanged (§1 serialized shape); see Review targets.
- **Security**: pure deterministic rules-engine and observation refactor—no auth, secrets, outbound network, or untrusted external inputs. `lf security-review` is not needed.

---

## What goes

Deleted in this change:
- `Effect::TriggerModes(Modes)` (`managym/state/src/ability.rs`) and its `unreachable!("trigger modes are chosen at placement")` arm in `managym/src/flow/resolution.rs`.
- `Effect::contains_trigger_modes` (`managym/state/src/ability.rs`) and the `debug_assert!` calling it in `managym/src/flow/triggers.rs`.
- `TriggerModes` branches in `managym/src/scene/instructions.rs`, `managym/src/agent/ability_description.rs`, `managym/src/agent/heuristic/knowledge.rs`, `managym/cards/tests/cards/observability.rs`, `managym/cards/tests/cards/definitions.rs`, and the `TriggerModes`-placement JSON lint in `managym/tests/rules/cr_603_triggers.rs` (the `TargetClause` lint stays).
- `OnceEachTurnKey` (`managym/src/flow/turn.rs`), `inline_effects` and the carriers' `intervening_if` (both now inside `inline`).
- `granted_event` (`managym/src/flow/triggers.rs`) and `ObjectLki::granted_trigger` (`managym/state/src/game_object.rs`).
- `SpellLki.copiable` (`managym/state/src/stack_object.rs`), `GameState::trigger_names_spell` (`managym/src/flow/triggers.rs`), the capture branch in `managym/src/flow/zones.rs`, the release scan in `remove_stack_ability` (`managym/src/flow/zones.rs`), the release loop in `exile_stack` (`managym/src/flow/resolution.rs`), and the `spell_lki` copiable scan in `managym/src/flow/interchangeable.rs`.

Explicitly excluded:
- Worker panic recovery policy (tracked separately by MTG-413).
- Public Python API changes (`manabot` published modules and `managym/__init__.pyi` stay unchanged).
- `ObjectLki.inherited_from` (retained for departed-permanent LKI inspection in `effect_execution.rs`).

---

## Passes

### Pass 1 — `TriggerProgram`, `TriggerRuleBody`, modal cards, and token vocabulary (highest risk first)
1. Add `TriggerProgram` and `TriggerRuleBody` to `managym/state/src/ability.rs`; remove `Effect::TriggerModes` and `Effect::contains_trigger_modes`; update `Ability::Triggered`, `Effect::CreateDelayedTrigger`, `Effect::WhenYouDo`, `TriggerRule`, `DelayedEffects`, and the carriers' `inline: Option<Box<InlineTrigger>>` (with `TriggerEvent`, so every producer states its event in this pass).
2. Convert all modal cards (~26 cards + `Cemetery Desecrator`), delayed/reflexive producers, and `Ability::Triggered` definitions across `managym/cards/src/` and test fixtures; add concise constructors (`Ability::triggered`, `Ability::triggered_if`, `Ability::modal`) where helpful.
3. Project trigger programs with `TriggerRuleBody` in `ProgramProjection::of_trigger`, `DelayedEffects`, `ContinuationFrame`, and `Scene` (`scene/instructions.rs`, `scene/choices.rs`, `scene/mod.rs`, `scene/delayed.rs`).
4. Update `record_vocabulary.rs`, `token_renames.rs`, `observability.rs`, `definitions.rs`, and `cr_603_triggers.rs`.
5. Build the extension and verify `test_checkpoint_binding.py` (champion vocabulary) and `test_pinned_pilot.py` (expected to pass with no re-record; if probabilities move, diff the token streams against `origin/main`, fix any non-modal or condition-free difference, and re-record only for a remaining modal or intervening-if difference, quoting that diff as the reason).

### Pass 2 — Trigger identity, event provenance, and reader audit
1. Add `inherited_from` to `EffectiveTrigger`, `PendingTrigger`, and `TriggeredAbilityOnStack`; replace `OnceEachTurnKey` with `AbilityKey` in both per-turn maps; delete `granted_event` and `ObjectLki::granted_trigger`.
2. Fix `check_triggers_for_event` to pass `grant.ability_index`, populate `inherited_from` in `Operation::Inherit` and `with_grant`, convert `cast_triggers` (`YouCastThis`) to printed `PendingTrigger`s, and check each producer's `TriggerEvent` (condition, delayed, reflexive).
3. Update all audited readers: `ability_description.rs` (neutral wording on `Reflexive`, `"delayed ability"` on `Delayed`, condition wording on `Condition`), `continuation.rs` (`inherited_from` on pending + stacked frames, `trigger_damage` reading `TriggerRule::condition()`), `resolution.rs` (`EffectFrame` identity, `copiable_ability`, `catalog_join_misses` for inherited/modal triggers), `turn.rs`/`decision.rs`/`payment.rs`/`observation.rs`/`hash.rs`/`interchangeable.rs` (`AbilityKey`, including `MayOnceEachTurn`).
4. Add directed regression tests:
   - Koh inheriting a TLA non-modal 2-trigger witness (`Appa, Steadfast Guardian` and/or `Sokka, Bold Boomeranger` / `Fire Lord Azula`) firing slot 1: checks nonzero `ability_index == 1`, `inherited_from`, Koh source/controller, shared observation event label, stack copy, and suspended resolution.
   - Koh inheriting `South Pole Voyager` and `Venom Connoisseur`: verifies independent resolution counts and `stack_object.ability_resolutions`.
   - Koh inheriting `Olivia's Attendants`: verifies `trigger_damage` reports dealt damage rather than consulting Koh's face.
   - Koh inheriting `Earth Kingdom General`: the once-each-turn option is offered, is spent under an `Acquired` key, and is offered again after Koh re-chooses the card through a new grant the same turn.
   - A delayed trigger on the stack whose source's printed slot 0 has resolved this turn reports `ability_resolutions == 0`.
   - `Cityscape Leveler`: verifies `"When you cast this spell"` cast-trigger label, a genuinely delayed trigger (`"delayed ability"`, e.g. Unearth end-step exile), and a reflexive trigger using neutral wording without `"delayed ability"`.

### Pass 3 — Departed spell copy ownership on triggers (MTG-683 follow-up)
1. Add `departed_spell: Option<Arc<CopiableSpell>>` to `PendingTrigger` and `TriggeredAbilityOnStack`; attach it lazily in `zones.rs` when a spell leaves the stack to every matching waiting/stacked trigger.
2. Move copy readers (`retarget.rs`, `resolution.rs`, `decision.rs::OrderSpellCopies`), effect-projection readers (`effect_execution.rs`), and `interchangeable.rs` onto trigger/frame-owned `departed_spell`.
3. Remove `SpellLki.copiable`, `trigger_names_spell`, and the `remove_stack_ability` / `exile_stack` release scans while keeping ordinary spell history in `SpellLki`.
4. Update `stx.rs` (preserving Ward + Teach by Example + Sundial + Forest payment grouping) and `match_state_hash_tests.rs`.

### Pass 4 — Full validation & hygiene
1. Run `cargo fmt --manifest-path managym/Cargo.toml --all`, `cargo check -p managym --features python`, and atomic `.so` rebuild.
2. Run debug Rust suites (`rules_tests`, affected card roots, `observability`, `definitions`, `match_state_hash_tests`, `game.rs` `size_of` checks) and Python checks (`test_pinned_pilot.py`, `test_checkpoint_binding.py`, `test_public_api_contract.py`, `scripts/verify_plan.py run`).
3. Verify frozen semantic replay digests and Academy fixtures; record any expected canonical-state or pilot updates cleanly with reasons.

---

## Review targets

Set by the plan concept review (`.lf/scratch/concept-review.html`); each is checkable on the built branch.

1. **Non-modal tokens are unchanged.** For every catalog definition without a modal trigger, `rules_tokens` equals `origin/main` byte for byte, and `tests/model/test_pinned_pilot.py` passes without a re-record (or the recorded reason quotes a modal / intervening-if token diff).
2. **One carried rule.** `PendingTrigger` and `TriggeredAbilityOnStack` have no `inline_effects`, `intervening_if` or `event` field; `inline: Option<Box<InlineTrigger>>` is the only place an occurrence's own event, condition and program live, and no `TriggerEvent`/`TriggerRuleEvent` variant is named `Unknown`.
3. **One per-turn ability key.** `OnceEachTurnKey` and `TriggerResolutionKey` do not exist; both per-turn maps key on `AbilityKey` built from `AbilitySet`; the Earth Kingdom General and delayed-trigger-count tests above pass; `EffectFrame.ability_face` is never a donor definition.
4. **Two owners of departed spell data.** `EffectFrame` has no `departed_spell`; `SpellLki.copiable`, `trigger_names_spell` and both release scans are gone; the Ward + Teach by Example case passes.

## Deferred findings

- A continuous-effect program trigger (`program: true`) shows its event in the text description but not in learning tokens. Projecting `InlineTrigger.event` there adds tokens to existing checkpoints: separate outcome, needs a pilot decision.
- `TriggerEvent::Delayed` could carry its `DelayedTriggerEvent` for wording ("at the beginning of the next end step"). Outside the brief.
- `used_trigger_grants` is the acquired half of `ability_triggers_this_turn` and could fold into the `AbilityKey` map. The diff does not touch that mechanism.

## Docs

Updated in place ahead of implementation:
- `docs/engine.md` (`TriggerProgram` authoring example and token serialization, `AbilityKey` per-turn count identity in Replay, departed-spell copy ownership on triggers, and triggered ability identity/provenance/descriptions)
- `managym/README.md` (`TriggerProgram`, `TriggerRuleBody`, inherited provenance, `TriggerEvent` wording, and `AbilityKey` per-turn counts under Architecture)
- `docs/observation-and-model.md` (`ContinuationFrame.inherited_from`, `trigger_damage`, `Permanent` vs `StackObject` `ability_resolutions`, and `TriggerRuleBody` vs resolving `RESOLUTION` frames)
- `managym/cards/AGENTS.md` (`TriggerProgram` authoring on `Ability::Triggered`, `Effect::CreateDelayedTrigger`, and `Effect::WhenYouDo`)
