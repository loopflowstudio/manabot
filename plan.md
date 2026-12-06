# MTG-710 — FIN 5: history and characteristic queries

## Scope & Engine Audit

- **Target:** 54 unbuilt cards (`history` and `queries` cohorts of Final Fantasy, `FIN`).
  - **53 new cards** in [fin.rs](managym/cards/src/fin.rs), tests in [fin.rs](managym/cards/tests/cards/fin.rs) (Cargo root: `--test fin`).
  - **1 reprint** (`Dark Confidant`, first printed in Ravnica `rav`, Scryfall ID `94f7a441-bf2d-46fb-a7b6-9bd6137f86d9`) in [rav.rs](managym/cards/src/rav.rs), tests in [rav.rs](managym/cards/tests/cards/rav.rs) (Cargo root: `--test n_r`, filter `rav::`).
- **Blocked on other Tasks:** None. Every card's referenced subtypes (all 40 checked against [subtype.rs](managym/state/src/subtype.rs)) and tokens (`token.hero`, `token.treasure`, `token.wizard_0_1_b` in [tokens.rs](managym/cards/src/tokens.rs)) already exist. Existing Equipment cards in the catalog (`fdn`, `fin`, `fra`, `vow`, `khm`, `mrd`) supply real test partners without waiting on FIN 4 (`MTG-714`).
- **Ledger status:** All 54 entries in `.lf/wave/coverage/review.jsonl` already have accurate cohorts, dependencies, and obligations; remove all 54 rows in the admitting PR once built and tested.
- **Limited collation closure:** FIN is split across 7 batch Tasks under `MTG-708` (`MTG-710` is batch 5 of 7; `MTG-709`, `MTG-712`, `MTG-713`, `MTG-714`, `MTG-715` remain). `MTG-710` does **not** promote `fin` into `CLOSED_LIMITED_SETS` / `CLOSED_COLLATIONS`; the final FIN batch runs `refresh_collation.py`, `coverage.py report --set fin --close fin`, and `validate_collation.py --table --set fin`.
- **Audit summary against real engine types (`managym/state/` & `managym/src/flow/`):**
  - **49 cards compose directly** from existing engine primitives (verified live against `ability.rs`, `card.rs`, `effect.rs`, `predicate.rs`, `resolution.rs`, `triggers.rs`, `proposed_event.rs`, `sba.rs`, `mana.rs`).
  - **3 cards need targeted shared-authority extensions** (`Ether`, `Torgal, A Fine Hound`, `Cloud, Midgar Mercenary`).
  - **1 unification + deletion** generalizes `Effect::DealDamage` to multi-source `by` with per-source `ObjectSelector::Affected`, unlocking `Bartz and Boko` and `Self-Destruct` cleanly and **deleting `Effect::TargetCreaturesDealPowerDamageToLastTarget`** across all 6 existing callers (`tla`, `fdn`, `vow`, `dmu`, `hob`). Verified `tests/fixtures/pinned_pilot/v11/game.json` uses only `{Gray Ogre, Mountain}` vs `{Badgermole Cub, Forest}`, so this deletion does not break `scripts/pinned_pilot.py`.

---

## Shared mechanisms

### 1. Exile-self mana ability cost & delayed-trigger mana suffix (Witness: `Ether`)

- **CR rules:** CR 605.1a (activated mana ability criteria: could add mana, no target, not a loyalty ability), CR 605.3b (resolves immediately without using the stack), CR 601.2g–i (mana abilities activated while casting a spell resolve before the spell becomes cast), CR 603.7 (delayed triggered ability), CR 707.10 (copying a spell on the stack).
- **External precedent:**
  - **Phase:** `crates/engine/src/game/mana_payment.rs` (Food Chain tests L5312–6119) models exile-cost mana abilities explicitly through `PayCostKind::ExileFromManaZone` so payment asks for a real exile cost rather than silently auto-tapping; `triggers.rs` L560/18593 tracks delayed triggers separately from permanent triggers. No `Ether` card test yet.
  - **Forge:** `forge-gui/res/cardsfolder/e/ether.txt` defines `A:AB$ Mana | Cost$ T Exile<1/CARDNAME> | Produced$ U | SubAbility$ DBTrigger` with `SVar:DBTrigger:DB$ DelayedTrigger | Mode$ SpellCast | ValidCard$ Instant,Sorcery | ThisTurn$ True | Execute$ EffTrigCopy`.
  - **XMage:** `Mage.Sets/src/mage/cards/e/Ether.java` uses `BasicManaAbility` (`BlueManaAbility`) + `addCost(new ExileSourceCost())` + `addEffect(new CreateDelayedTriggeredAbilityEffect(new CopyNextSpellDelayedTriggeredAbility()))` + `setUndoPossible(false)` because exiling itself and installing a delayed trigger are irreversible side effects.
- **Single owner:** `ActivatedAbilityDefinition::mana_parts` / `is_mana_suffix_effect` in [card.rs](managym/state/src/card.rs) and the mana-payment execution path in [mana.rs](managym/src/flow/mana.rs).
- **Managym choice:**
  1. In `managym/state/src/card.rs`:
     - Add `ActivatedAbilityDefinition::exiles_source(&self) -> bool` (`self.pays_with(&ObjectSelector::This, How::Exiled)`).
     - Allow `How::Exiled` on `ObjectSelector::This` in `mana_parts()` (and include `self.exiles_source()` in `finite`).
     - Allow `Effect::CreateDelayedTrigger { .. }` in `is_mana_suffix_effect()` (always untargeted, never touches libraries, safe off the stack per CR 605.1a).
  2. In `managym/src/flow/mana.rs`, `managym/src/flow/decision.rs`, `managym/src/flow/mana/coupled.rs`, and `managym/src/flow/mana/matcher.rs`:
     - Replace `sacrifice_source: bool` on `ManaUpfrontActivation` (`decision.rs`), `ManaAbility` / `ManaActivation` (`mana.rs`), and its coupled/matcher consumers (`coupled.rs`, `matcher.rs`, plus unit tests in `mana/tests.rs` and `mana/matcher/tests.rs`) with `source_departure: Option<How>` (`Some(How::Sacrificed)` or `Some(How::Exiled)`), unifying self-sacrifice and self-exile across `payment_sources()`, `is_free_tap()`, `ActivationFacts` (sets `sacrifices` / departure reservation and `rule_source` just like self-sacrifice), `mana_activation_has_side_effects()` (already `true` via `source_leaves()` and `effects.len() > 1`, so Ether is offered as a priority float even in `Auto` mana mode and never auto-tapped silently), and `complete_mana_payment()` (enqueues `Effect::exile(ObjectSelector::This)` for `How::Exiled` vs `Effect::sacrifice_this()` for `How::Sacrificed`).
     - Because `mana_suffix_life_delta()` returns `None` for `CreateDelayedTrigger`, `facts.unverified_suffix` is already `true`, keeping `automatic = false` and preventing silent auto-payment.
     - No new `Effect`, `Decision`, or observation columns; `CreateDelayedTrigger` already has full v11 projection, fork identity, and replay support.
- **Rust test scenarios to reproduce:**
  - `ether_is_a_mana_ability_and_cannot_be_responded_to` (CR 605.1a / ruling `071a60bf61b6`): activating Ether at priority does not use the stack, immediately exiles Ether (no dies/sacrifice trigger), adds `{U}`, and installs the delayed trigger.
  - `ether_activated_during_spell_casting_copies_that_very_spell` (CR 601.2g–i): activating Ether while paying the mana cost of an instant/sorcery spell creates the delayed trigger before the spell becomes cast, so that spell itself is copied.
  - `ether_copies_next_instant_or_sorcery_without_spending_its_mana_and_ignores_creatures` (ruling `863d75fe3514`): casting a creature spell does not consume the delayed trigger; casting a targetless or differently funded instant/sorcery still triggers the copy; the second instant/sorcery that turn is not copied; unused trigger expires at end of turn.
  - `ether_copy_preserves_x_modes_division_additional_costs_and_optional_retargeting` (rulings `14bfa148ad11`, `587976f81ec6`, `7c3226d1e684`, `b82e19f5458c`, `d26f5a8e1ec1`, `e8311f6d702d`): verify copy is not cast, keeps X/modes/kicker/division, and allows optional retargeting.

---

### 2. Entry-time evaluation for `Modification::EntersWithCounters` (Witness: `Torgal, A Fine Hound`)

- **CR rules:** CR 614.1c ("enters with an additional ..." is a replacement effect), CR 608.2h (information from the game is determined once, when the effect is applied — i.e., as the creature enters the battlefield, not when the cast trigger resolves), CR 614.12 (applying entry replacement effects), CR 601.2i (first matching spell cast this turn counts prior casts even before source entered or if countered).
- **External precedent:**
  - **Phase:** `crates/engine/src/game/replacement.rs` evaluates replacement quantities at application time inside `replace_event` (`pipeline_loop`).
  - **Forge:** `forge-gui/res/cardsfolder/t/torgal_a_fine_hound.txt` uses `DB$ Effect | RememberObjects$ TriggeredCard | SetChosenNumber$ X`, which **eagerly locks** the Dog/Wolf count at trigger resolution — a rules divergence from CR 608.2h/614.1c.
  - **XMage:** `Mage.Sets/src/mage/cards/t/TorgalAFineHound.java` (`TorgalAFineHoundEffect.replaceEvent`) computes `xValue.calculate(game, source, this)` **as the Human enters the battlefield**, matching CR 608.2h/614.1c, and tracks first Human creature spell per player per turn in a game-scoped watcher (`TorgalAFineHoundWatcher`) so Torgal entering after an earlier Human spell does not trigger on the second.
- **Single owner:** `Modification::EntersWithCounters` in [effect.rs](managym/state/src/effect.rs) and entry replacement application in [proposed_event.rs](managym/src/flow/proposed_event.rs).
- **Managym choice:**
  1. Change `Modification<N>::EntersWithCounters { kind: CounterKind, count: N }` -> `EntersWithCounters { kind: CounterKind, count: Box<EffectValue> }` (keeping `Modification` compact without widening its enum size; `N` remains for P/T modifications that *do* lock at resolution under CR 608.2h/611.2c).
  2. In `proposed_event.rs` (`ReplacementCandidate` L595–668, `EntersWithCounters` collection L3212–3228, application L3565–3580):
     - Add `#[serde(skip_serializing_if = "Option::is_none")] pub(crate) effect_controller: Option<PlayerId>` to `ReplacementCandidate`, populated with `Some(record.controller)` in `ReplacementCandidate::effect_replacement` (`None` for printed/rule/static candidates). Because `effect_replacement` keys `identity.source = object` (the entering Human spell), `candidate.source() == *object_id` would otherwise fall back to `entry_controller` instead of Torgal's controller.
     - Pass `count: (**count).clone()` directly into `ReplacementEffect::EntersWithCounters` and at L3568–3575 resolve `controller` via `candidate.effect_controller.or_else(...)` and guard `Asker::Entering` with `source == *object_id && candidate.effect_controller.is_none()`, so `"you"` in `for each Dog and/or Wolf you control` always reads Torgal's controller at entry time even if Torgal left the battlefield or the Human spell changed controllers on the stack.
  3. Update `Summon: Fenrir` in `fin.rs:1046` (`count: Box::new(1.into())`), `observation.rs:954` (`data.amount = match count.as_ref() { EffectValue::Fixed(n) => Some(*n), _ => None }`, `data.program` already serializes the full `Modification`), `ability_description.rs:3302`, and `record_vocabulary.rs:606/643`.
  4. `TriggerCondition::Casts { who: You, predicate: Human + Creature, nth: Some(1), targets: Any }` already checks `PlayerTurnHistory::casts_before` with `recorded_cast_matches_predicate` (`triggers.rs:3090`), handling non-Human spells before the first Human, countered first Human, and Torgal entering mid-turn.
- **Rust test scenarios to reproduce:**
  - `torgal_counts_dogs_and_wolves_on_entry_not_at_trigger_resolution` (CR 608.2h/614.1c): cast first Human creature spell; let Torgal's trigger resolve; destroy Torgal (or flash in another Wolf) before the Human resolves -> Human enters with the updated entry-time Dog/Wolf count (0 if Torgal died, +1 if extra Wolf entered).
  - `torgal_only_triggers_for_first_human_creature_spell_each_turn`: non-Human spell first still allows first Human to trigger; countered first Human prevents second Human from triggering; Torgal entering after a Human spell was already cast does not trigger on the second Human; a creature that is both Dog and Wolf counts once; `{T}: Add one mana of any color` works independently.

---

### 3. Host-to-attachment scope for trigger doubling: `StaticScope::AttachedToThis` (Witness: `Cloud, Midgar Mercenary`)

- **CR rules:** CR 603.2d (additional trigger occurrences), CR 603.10a (look-back-in-time for leaves-the-battlefield triggers when Cloud or attached Equipment dies), CR 607.2a (linked abilities stay linked across additional trigger instances), CR 301.5c (an Equipment cannot be attached to itself).
- **External precedent:**
  - **Phase:** `crates/engine/src/game/triggers.rs` L18558 (`LatchedRelativeProperty::AttachedToDoubler`: `watcher.attached_to == Some(doubler_id)`), L18593 (CR 603.2d: delayed triggers are never doubled), L18604–18608 (no blanket self-exclusion; `~ or an Equipment attached to it` names Cloud).
  - **Forge:** `forge-gui/res/cardsfolder/c/cloud_midgar_mercenary.txt` uses `S:Mode$ Panharmonicon | ValidCard$ Card.Self+equipped,Equipment.Attached`; `TriggerHandler.java` L196/348 latches `additionalTriggers` pre-event for look-back triggers.
  - **XMage:** `CloudMidgarMercenaryEffect.java` reads `getPermanentOrLKIBattlefield` so leaves-the-battlefield triggers work when Cloud dies equipped; `CloudMidgarMercenaryTest.java` tests (1) Cloud equipped with Skullclamp dying -> 4 cards drawn, (2) Memnite equipped with Skullclamp dying while Cloud is equipped with Loxodon Warhammer -> only 2 cards drawn, (3) Cloud equipped with Umezawa's Jitte dealing combat damage -> 4 charge counters.
- **Single owner:** `StaticScope` in [card.rs](managym/state/src/card.rs), `matches_static_scope` in [statics.rs](managym/src/flow/statics.rs), and `additional_trigger_times` / `snapshot_lookback_sources` in [triggers.rs](managym/src/flow/triggers.rs).
- **Managym choice:**
  1. Add `StaticScope::AttachedToThis(Box<CardPredicate>)` to `StaticScope` (symmetric inverse of `StaticScope::Attached`). In `matches_static_scope`: return `source.is_some() && self.attached_permanent(target) == source && matches(predicate)`. Note it intentionally does **not** restrict the Equipment's controller, matching Cloud's text *"an Equipment attached to it"* (even if an opponent controls the attached Equipment).
  2. Author Cloud's static as two disjoint `StaticAbility::TriggersAdditionalTime(AdditionalTriggers { scope, condition: Some(Condition::SourceMatches(CardPredicate { equipped: true, ..default() })) })` entries: `StaticScope::This` and `StaticScope::AttachedToThis(Box::new(CardPredicate::subtype("Equipment")))`. Since an Equipment cannot be attached to itself (CR 301.5c), no permanent can match both scopes.
  3. `snapshot_lookback_sources` (`triggers.rs:2421`) already precomputes `source.additional_triggers` before departure commits, so Cloud dying while equipped automatically doubles both Cloud's own dies/LTB triggers and attached Equipment's "when equipped creature dies" triggers.
  4. Wire `StaticScope::AttachedToThis` through `ability_description.rs`, `record_vocabulary.rs`, `layers.rs` / `statics.rs`, and `mana/profile.rs`.
- **Rust test scenarios to reproduce:**
  - `cloud_etb_tutors_equipment_and_shuffles`: searches library for Equipment, reveals, puts into hand, shuffles; may decline (fail to find).
  - `cloud_while_equipped_doubles_cloud_and_attached_equipment_triggers_not_other_equipment` (XMage scenarios 2 & 3 + ruling `71ddf46d7420`): while unequipped, Cloud's triggers fire once; while equipped, Cloud's own triggers (including Equipment-granted triggers) and the attached Equipment's triggers each fire twice with independent target/resolution choices; an Aura attached to Cloud or an Equipment attached to another creature triggers only once; opponent-controlled Equipment attached to Cloud still doubles.
  - `cloud_dying_while_equipped_doubles_dies_triggers_via_lki` (XMage scenario 1, CR 603.10a): Cloud equipped with a dies-trigger Equipment (or granted dies trigger via `Galuf's Final Act`) dying triggers twice.
  - `cloud_linked_equipment_triggers_share_exiled_set` (rulings `2ae143174978`, `bd854c06c9da`): verify both instances of a linked trigger on an attached Equipment link to its second ability and aggregate all exiled cards (reusing / paralleling `hob::bifur_and_wizards_staff_each_double_linked_exile_without_losing_the_sum`).

---

### 4. Unification: Multi-source `Effect::DealDamage` & deleting `Effect::TargetCreaturesDealPowerDamageToLastTarget` (Witnesses: `Bartz and Boko`, `Self-Destruct`, `Nibelheim Aflame`, plus 6 existing cards)

- **CR rules:** CR 120.2 (each creature is its own damage source — matters for deathtouch, lifelink, protection, prevention, damage triggers), CR 120.3 / 608.2c (simultaneous damage batch), CR 608.2b (partial target legality: illegal source deals no damage; legal source with illegal second target still deals damage to itself on `Self-Destruct`), CR 608.2h (power read once as spell/ability resolves).
- **External precedent:**
  - **Phase:** No bespoke "target creatures deal power damage to last target" effect variant; uses general damage resolution over resolved source/target sets.
  - **Forge:** `bartz_and_boko.txt` uses `DB$ EachDamage | DefinedDamagers$ Valid Bird.Other+YouCtrl | Defined$ ParentTarget | NumDmg$ Count$CardPower` (`EachDamageEffect.java`); `self_destruct.txt` uses `DamageMap$ True` + `TargetUnique$ True` + `DamageResolve` for simultaneous damage with one captured power.
  - **XMage:** `BartzAndBokoEffect.java` loops over controlled other Birds and deals each Bird's power from that Bird as source to the target creature; `SelfDestructEffect.java` checks that target 1 (source creature) is still on battlefield before dealing `power` to legal target 2 and to itself.
- **Single owner:** `Effect::DealDamage { amount, what, by }` in [ability.rs](managym/state/src/ability.rs) and [resolution.rs](managym/src/flow/resolution.rs), plus `GameValueEnv.affected_object` in `resolution.rs`.
- **Deleted symbol:** `Effect::TargetCreaturesDealPowerDamageToLastTarget` (removed from `ability.rs`, `resolution.rs`, `ability_description.rs`, `heuristic/knowledge.rs`, `observability.rs`, `definitions.rs`, and migrated in `tla.rs` [Allies at Last, Rocky Rebuke], `fdn.rs`, `vow.rs`, `dmu.rs`, `hob.rs`, `resolution_tests.rs`, `vow.rs` tests).
- **Managym choice:**
  1. Add `affected_object: Option<ObjectId>` to `GameValueEnv` (`resolution.rs:531–570, 691–696`):
     - In `GameValueEnv::bindings()`: when `self.frame.is_some()`, return `if self.affected_object.is_some() { ValueNeeds::RESOLUTION.union(ValueNeeds::AFFECTED) } else { ValueNeeds::RESOLUTION }` (`ValueNeeds::RESOLUTION` has `affected: false`, so `read_value` would otherwise reject `ObjectSelector::Affected`).
     - In `GameValueEnv::property()` and `objects()`: when `selector_base(of)` is `ObjectSelector::Affected` and `self.affected_object` is `Some(object)`, read `game.object_property_or_lki(object, property)` (layered power/toughness on battlefield, or LKI if departed) instead of falling through to `self.affected_printing()?`.
     - In `managym/cards/tests/cards/definitions.rs` (`walk_values`, L73–133): extend the static slot check to allow `bindings.union(Needs::AFFECTED)` for `("DealDamage", "amount")` when `fields.get("by").is_some_and(|v| !v.is_null())`.
  2. In `Effect::DealDamage { amount, what, by }` (`resolution.rs:3340`):
     - When `by: None`: unchanged single-source path (`frame.source_ref()`).
     - When `by: Some(selector)`: resolve all sources (`select_one_or_lki` for `Triggering`/`Remembered`, else `self.select(selector, frame)`). If `sources.is_empty()`, emit an empty `EventBatch` (which skips damage and clears `frame.damaged`/`frame.excess_damage` via `EventBinding::Damage`, handling illegal-source partial resolution cleanly). Otherwise, across **both** the `frame.slots(what)` path (`AllTargets`, `ClauseTarget(1)`) and the `resolve_affected(what, frame)` path (`Each`), emit one `ProposedEvent::Damage { source: Some(src), target, amount, combat: false }` per `(src, recipient)` pair in **one simultaneous `EventBatch`**, evaluating `amount` with `affected_object = Some(src)`.
  3. Express all multi-source / creature-sourced power damage cards with this single verb:
     - `Bartz and Boko`: `DealDamage { amount: Affected.property(Power, Sum), what: Target(creature_opponent_controls()), by: Some(each_other_you_control(subtype("Bird"))) }`.
     - `Self-Destruct`: `targeting: [one(creature_you_control()), one(any_target()).relation(DistinctFromEarlier)]`, `DealDamage { amount: Affected.property(Power, Sum), what: AllTargets, by: Some(ClauseTarget(0)) }`.
     - `Nibelheim Aflame`: `TargetClause(one(creature_you_control()), [DealDamage { amount: Affected.property(Power, Sum), what: Each { clause: creature(), except: Some(Except::Target), .. }, by: Some(ClauseTarget(0)) }, If(CastFrom { zone: Some(Graveyard), owner: None }, [DiscardHand(You), DrawCards(You, 4)])])`.
     - All 6 existing `TargetCreaturesDealPowerDamageToLastTarget` cards: `DealDamage { amount: Affected.property(Power, Sum), what: ClauseTarget(1), by: Some(ClauseTarget(0)) }` (keeping their exact `targeting` declarations).
- **Rust test scenarios to reproduce:**
  - `bartz_and_boko_affinity_and_each_other_bird_deals_own_power_as_separate_source` (ruling `655bc38e8a54`): affinity counts Birds; single target; two other Birds with distinct powers/keywords (e.g. one with lifelink/deathtouch, one blocked by protection from its color) each deal their own power from their own source; Bartz itself does not deal damage.
  - `self_destruct_deals_simultaneous_power_damage_and_respects_partial_legality` (rulings `5b07dda4586b`, `6b7efbc7fe74`): cannot target itself as second target (`DistinctFromEarlier`); legal creature + legal other target deals X simultaneously to both (one lifelink event); legal creature + illegal second target still damages itself; illegal creature + legal second target deals 0 damage to both.
  - `nibelheim_aflame_uses_creature_as_source_and_flashback_draws_four` (rulings `0c848233d30a`, `b542afbaf758`, `e5077c3ca1ab`, plus 6 shared flashback rulings): white creature damages protection-from-red creature; power read at resolution; illegal target fizzles entire spell including discard/draw; cast from graveyard (via flashback or another graveyard permission) discards hand and draws 4, exiled on leaving stack.
  - Existing tests for `tla::allies_at_last`, `tla::rocky_rebuke`, `fdn`, `vow`, `dmu`, `hob` all stay green without behavioral drift.

---

## Implementation Slices (Riskiest Primitive First)

### Slice 1 — Exile-self mana ability & delayed-trigger mana suffix (`Ether`)
- **Engine files:** `managym/state/src/card.rs`, `managym/src/flow/decision.rs`, `managym/src/flow/mana.rs`, `managym/src/flow/mana/coupled.rs`, `managym/src/flow/mana/matcher.rs`, `managym/src/flow/mana/tests.rs`, `managym/src/flow/mana/matcher/tests.rs`.
- **Card & test files:** `managym/cards/src/fin.rs`, `managym/cards/tests/cards/fin.rs` (1 card: `Ether`).
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-engine --lib mana -p managym-cards --test fin -E 'test(ether)')`

### Slice 2 — Entry-time dynamic `Modification::EntersWithCounters` (`Torgal, A Fine Hound`)
- **Engine files:** `managym/state/src/effect.rs`, `managym/src/flow/proposed_event.rs`, `managym/src/flow/resolution.rs`, `managym/src/agent/observation.rs`, `managym/src/agent/ability_description.rs`, `managym/src/agent/record_vocabulary.rs`.
- **Card & test files:** `managym/cards/src/fin.rs` (`Summon: Fenrir` update + `Torgal, A Fine Hound`), `managym/cards/tests/cards/fin.rs` (1 card).
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-engine --lib proposed_event -p managym-cards --test fin -E 'test(torgal) | test(fenrir)' --test observability)`

### Slice 3 — `StaticScope::AttachedToThis` for trigger doubling (`Cloud, Midgar Mercenary`)
- **Engine files:** `managym/state/src/card.rs`, `managym/src/flow/statics.rs`, `managym/src/flow/triggers.rs`, `managym/src/flow/mana/profile.rs`, `managym/src/agent/ability_description.rs`, `managym/src/agent/record_vocabulary.rs`.
- **Card & test files:** `managym/cards/src/fin.rs`, `managym/cards/tests/cards/fin.rs` (1 card: `Cloud, Midgar Mercenary`).
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-engine --lib record_vocabulary -p managym-cards --test fin -E 'test(cloud_midgar_mercenary)' --test observability)`

### Slice 4 — Multi-source `Effect::DealDamage` unification & damage-query spells (5 FIN cards + 6 migrated cards)
- **Engine files:** `managym/state/src/ability.rs`, `managym/src/flow/resolution.rs`, `managym/src/agent/ability_description.rs`, `managym/src/agent/heuristic/knowledge.rs`, `managym/src/flow/resolution_tests.rs`.
- **Deleted symbol:** `Effect::TargetCreaturesDealPowerDamageToLastTarget`.
- **Migrated cards:** `managym/cards/src/{tla,fdn,vow,dmu,hob}.rs` + `managym/cards/tests/cards/{observability,definitions,vow}.rs`.
- **New FIN cards (5):** `Bartz and Boko`, `Self-Destruct`, `Nibelheim Aflame`, `Judgment Bolt` (5 to target creature via `Effect::deal_damage` + Equipment-count to `PlayerSelector::TargetController` via `Effect::DealDamageToPlayer`, matching `vow::rending_flame`; retains LKI controller provenance if the creature leaves during a damage replacement and fizzles completely if target is illegal before resolution), `Slash of Light` (creatures + Equipment; animated Equipment creature counts twice).
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-cards --test fin --test tla --test fdn --test vow --test d_g --test hob --test catalog --test observability -E 'test(bartz_and_boko) | test(self_destruct) | test(nibelheim_aflame) | test(judgment_bolt) | test(slash_of_light) | test(allies_at_last) | test(rocky_rebuke) | test(felling_blow) | test(quarrel) | test(bite_down) | test(wolf_strike) | test(every_effect_variant)')`

### Slice 5 — Paid-mana & cast/action history triggers (11 FIN cards)
- **Cards (11):** `The Prima Vista`, `Sahagin`, `Ultros, Obnoxious Octopus`, `Blazing Bomb`, `Prompto Argentum`, `Shantotto, Tactician Magician`, `Tellah, Great Sage`, `Shambling Cie'th`, `Black Waltz No. 3`, `Queen Brahne`, `Matoya, Archon Elder`.
- **Key scenarios (rulings + XMage/Forge):**
  - Paid-mana triggers (`The Prima Vista`, `Sahagin`, `Ultros`, `Blazing Bomb`, `Prompto`, `Shantotto`, `Tellah`): actual mana paid (reduced/free spells fail threshold; taxed/X/kicked spells pass threshold); all resolve before and even if triggering spell is countered (`spell_lki.spent` retained).
  - `Tellah, Great Sage`: 8+ mana creates Hero, draws 2, sacrifices Tellah, and still deals X damage to each opponent even if Tellah already left before resolution (ruling `348b29f9483b`).
  - `Ultros, Obnoxious Octopus`: 8+ mana triggers both the 4-mana tap/stun ability and the 8-mana +8 counters ability.
  - `Sahagin`: gaining "can't be blocked" after blockers are declared does not undo existing blocks (ruling `6c76b65e4c29`).
  - `Blazing Bomb`: sacrifice activation reads LKI power (`ddf0d591bd28`) and sorcery timing.
  - `Shambling Cie'th`: enters tapped; graveyard trigger offers optional `{B}` payment and returns only that exact graveyard card.
  - `Matoya, Archon Elder`: draws after scry/surveil completes, including scry 1 / surveil 1 on an empty library (CR 701.22/701.25), and does not trigger on scry 0.
  - `Queen Brahne`: prowess + attack creates `token.wizard_0_1_b` (distinct source for damage triggers).
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-cards --test fin -E 'test(prima_vista) | test(sahagin) | test(ultros) | test(blazing_bomb) | test(prompto) | test(shantotto) | test(tellah) | test(shambling_cieth) | test(black_waltz) | test(queen_brahne) | test(matoya)')`

### Slice 6 — Death, life-gain, combat & turn-history triggers (14 FIN cards)
- **Cards (14):** `Aerith Gainsborough`, `Minwu, White Mage`, `G'raha Tia`, `Al Bhed Salvagers`, `Judge Magister Gabranth`, `Sephiroth, Planet's Heir`, `Jenova, Ancient Calamity`, `Galuf's Final Act`, `Kain, Traitorous Dragoon`, `Ultimecia, Temporal Threat`, `Deadly Embrace`, `Hope Estheim`, `Magic Pot`, `Loporrit Scout`.
- **Key scenarios (rulings + XMage/Forge):**
  - `Aerith Gainsborough` & `Minwu, White Mage`: single "for each" life gain triggers once (`3a7fcfb76356`, `57923fa03d31`); two lifelink creatures trigger twice while one lifelink creature splitting trample/multi-block combat damage triggers once (`e6e666097f17`, `d5e7952a042b`); lethal damage simultaneous with lifelink kills Aerith/Cleric before trigger resolves (`5e65d5595620`, `910be66a8e9c`); Aerith dying to `-1/-1` counters uses pre-annihilation `+1/+1` counter LKI (`68b59d207d26`, CR 704.8).
  - `G'raha Tia`: simultaneous deaths of G'raha + other creatures/artifacts trigger once (`f5f42f3cecc0`); once-each-turn cap holds across turn and resets on blink; dual-typed artifact creature counts once.
  - `Al Bhed Salvagers` & `Judge Magister Gabranth`: noncreature artifact dies triggers (`869acc925e33`); simultaneous deaths including Salvagers itself trigger once per dying permanent (`927065af1002`); artifact creature triggers once, not twice.
  - `Jenova, Ancient Calamity`: combat trigger puts Jenova's power (LKI if departed, `0deb325b7e25`) counters and adds `Mutant` indefinitely (`EffectDuration::Indefinite`) on up to one other creature; own-turn Mutant death draws LKI power (`5cfd6ea0f2e5`); simultaneous death with Jenova triggers for each Mutant including Jenova if Mutant (`fa2355dd6ebf`); opponent-turn Mutant death does not trigger.
  - `Galuf's Final Act`: granted dies trigger reads departed creature's LKI power including the +1/+0 (`981bac53183d`) and puts counters on up to one target creature.
  - `Kain, Traitorous Dragoon`: flying only during your turn; combat damage to opponent transfers control and triggers draw + tapped Treasures + life loss equal to damage; if Kain left battlefield before trigger resolves (control does not change -> `Condition::Moved` false), none of the "if they do" effects occur.
  - `Deadly Embrace`: destroys opponent creature and counts it in `CreaturesDied` this turn; if indestructible or replaced by exile, doesn't add to count; if target illegal, fizzles and draws 0 (`f504e603fe87`).
  - `Hope Estheim`: end-step mill reads gross `TurnCount::LifeGained` (not net life delta), calculated once at resolution (`60768940f350`).
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-cards --test fin -E 'test(aerith) | test(minwu) | test(graha) | test(al_bhed) | test(gabranth) | test(sephiroth_planets_heir) | test(jenova) | test(galufs_final_act) | test(kain) | test(ultimecia) | test(deadly_embrace) | test(hope_estheim) | test(magic_pot) | test(loporrit)')`

### Slice 7 — Static queries, CDAs, landfall & special triggers (20 FIN cards + 1 RAV reprint)
- **FIN cards (20):** `Adelbert Steiner`, `Gaelicat`, `Snow Villiers`, `You're Not Alone`, `Scorpion Sentinel`, `Demon Wall`, `Barret Wallace`, `Cactuar`, `Gigantoad`, `Gran Pulse Ochu`, `Jumbo Cactuar`, `Ride the Shoopuf`, `Tifa Lockhart`, `Cid, Timeless Artificer`, `Cloud of Darkness`, `Golbez, Crystal Collector`, `Omega, Heartless Evolution`, `Tidus, Blitzball Star`, `Rosa, Resolute White Mage`, `Xande, Dark Mage`.
- **RAV reprint (1):** `Dark Confidant` in `managym/cards/src/rav.rs`, tests in `managym/cards/tests/cards/rav.rs` (root `--test n_r`, filter `rav::dark_confidant`).
- **Key scenarios (rulings + XMage/Forge):**
  - `Golbez, Crystal Collector` (XMage `GolbezCrystalCollectorTest.java`, rulings `3d966b55b018`, `d2e5abcdeafb`): artifact ETB surveil 1 (not nonartifact, not opponent artifact); end step intervening-if checks 4+ artifacts at trigger AND resolution; 4–7 artifacts returns without life loss; 8+ artifacts returns and opponent loses life equal to returned card's off-battlefield power (including CDA creatures); artifact destroyed in response dropping below 8 skips life loss; target exiled in response fizzles whole ability even with 8+ artifacts.
  - `Dark Confidant` (rulings `ee8b9edf995b`, `15c4f089f0cb`): reveals top card, moves to hand (not a draw — no draw trigger/replacement), loses life equal to mana value; `{X}` card in library has MV 0; empty library does nothing and does not lose game; DFC uses front-face MV.
  - `Snow Villiers` (ruling `5fd499d779e9`): CDA power works in hand/graveyard/library/stack as well as battlefield, counting Snow Villiers itself on battlefield.
  - `Jumbo Cactuar`: attack trigger grants `+9999/+0` until end of turn; verify combat damage, life total arithmetic, and policy observation projection (`test_input_scales.py`).
  - `Tifa Lockhart` (ruling `9c3633f9cbd9` + 3 shared landfall rulings): landfall doubles current power (including compounding multiple landfalls and negative power CR 701.10b).
  - `Ride the Shoopuf` (rulings `82cbbcb98ef1`, `bb1b969ba2ca` + 3 shared landfall rulings): indefinite animation stays across turns until departure; summoning sickness applies if not controlled since turn began.
  - `Cid, Timeless Artificer` (ruling `5bfc44cb6b1d`): counts Artificers on battlefield + in your graveyard; boosts artifact creatures and Heroes (artifact creature Hero boosted once per Artificer); `AnyNumberInDeck` allows >4 copies in constructed deck validation; Cycling `{W}{U}`.
  - `Omega, Heartless Evolution` (ruling `9f7efb6760e1`): 0 targets chosen still gains X life; 1 chosen target becoming illegal fizzles whole ability (no life gained); nonbasic land count evaluated at resolution.
  - `Gigantoad` (ruling `b774909c02c2`) & `Scorpion Sentinel` & `Gaelicat` & `Adelbert Steiner` & `Xande, Dark Mage`: live static thresholds/counts; nonlethal damage on Gigantoad becomes lethal when land count drops below 7.
  - `Gran Pulse Ochu` (ruling `a080fd4f851a`) & `Cloud of Darkness` (ruling `d880f56a8e4e`): bonus/debuff locked once at resolution even if graveyard changes later.
  - `Demon Wall`: any counter (e.g. +1/+1 or stun) allows attacking despite defender.
  - `Cactuar`: end-step intervening-if does not trigger on the turn it entered, bounces on the next turn's end step.
  - `Barret Wallace` (ruling `a20bc7b3c743`): counts equipped *creatures* (one creature with two Equipment = 1 damage), evaluated at resolution, untargeted damage to defending player.
  - `You're Not Alone`: checks 3+ creatures at resolution.
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-cards --test fin --test n_r -E 'test(dark_confidant) | test(golbez) | test(snow_villiers) | test(jumbo_cactuar) | test(tifa_lockhart) | test(ride_the_shoopuf) | test(cid_timeless) | test(omega_heartless) | test(demon_wall) | test(cactuar) | test(barret_wallace) | test(xande)')`

### Slice 8 — Authoritative Rulings, Metadata Refresh & Card-Batch Handoff Checks
- **Scryfall fixture & printing metadata:**
  - Append the 54 Scryfall entries (text append, never JSON re-dump) to `managym/tests/fixtures/scryfall_cards.json` (`Dark Confidant` under `rav` first printing).
  - Rebuild & atomically install the native Python extension (`maturin build --release` from `managym/`).
  - Refresh `reprints.tsv`, `boosters.tsv`, `oracle_ids.tsv` via `uv run python scripts/cards/refresh_printings.py <default-cards.jsonl.gz>` and run `check_scryfall.py --set fin --key rav.dark_confidant`.
  - Remove all 54 admitted cards from `.lf/wave/coverage/review.jsonl`.
  - Refresh Academy fixtures (`uv run --extra dev python scripts/refresh_academy_fixtures.py`) and re-record canonical conformance receipts in place (`./scripts/record-conformance`).
- **Oracle rulings ledger (80 WotC rulings + 18 zero-ruling cards):**
  - Run `uv run --no-project python scripts/rulings_census.py --set fin --dump-missing` and add:
    - **18 zero-ruling keys** to `managym/tests/fixtures/oracle_rulings_none.txt` (sorted): `fin.adelbert_steiner`, `fin.cactuar`, `fin.demon_wall`, `fin.gaelicat`, `fin.judge_magister_gabranth`, `fin.jumbo_cactuar`, `fin.kain_traitorous_dragoon`, `fin.loporrit_scout`, `fin.magic_pot`, `fin.matoya_archon_elder`, `fin.rosa_resolute_white_mage`, `fin.scorpion_sentinel`, `fin.sephiroth_planets_heir`, `fin.tidus_blitzball_star`, `fin.torgal_a_fine_hound`, `fin.ultimecia_temporal_threat`, `fin.xande_dark_mage`, `fin.youre_not_alone`.
    - **80 ruling rows** to `managym/tests/fixtures/oracle_rulings.jsonl`:
      - **4 `out-of-scope`**: `fin.aerith_gainsborough` (`6a6a33273819`, Two-Headed Giant), `fin.minwu_white_mage` (`8068f8cb2cbb`, Two-Headed Giant), `fin.cid_timeless_artificer` (`5e94f74d8854`, Commander singleton), `fin.cloud_midgar_mercenary` (`ad92b11cc86d`, shared `informational note`).
      - **20 shared `tested` hashes** (reusing exact existing summaries from `oracle_rulings.jsonl`, pointing to FIN witnesses or shared witnesses): `Cloud` (`2ae143174978`), `Ether` (`14bfa148ad11`, `587976f81ec6`, `7c3226d1e684`, `b82e19f5458c`, `d26f5a8e1ec1`, `e8311f6d702d`), `Nibelheim Aflame` (`609c641e0e00`, `95eedbc1829c`, `a94cced1597b`, `b0c0a9f0be94`, `e0b1ee4c0f6a`, `f1c2ede49ae2`), `Queen Brahne` (`b36044bb7491`), `Ride the Shoopuf` (`13142a1c4160`, `4c755775b8e7`, `7e5f9c02980a`), `Tifa Lockhart` (`13142a1c4160`, `4c755775b8e7`, `7e5f9c02980a`).
      - **56 card-specific `tested` rulings** witnessed by the Rust `#[test]` functions in `fin.rs` and `rav.rs` listed in Slices 1–7.
    - Update `CLOSED_SETS` pinned count for `fin` in `managym/tests/rules/oracle_rulings_ledger.rs` (`615 -> 695`, verified against live census).
- **Card-batch handoff checks (all must pass and be recorded with tested commit):**
  ```bash
  (cd managym && CARGO_BUILD_JOBS=2 cargo test --test conformance_tests)
  (cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test catalog scryfall::)
  (cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests oracle_rulings)
  (cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings -- --nocapture)
  (cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib state_edit)
  (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)')
  uv run --no-project python scripts/card_tests.py
  uv run --no-project python scripts/rulings_census.py --set fin
  uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q
  uv run --extra dev pytest tests/model/test_input_scales.py -q
  uv run --extra dev pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py -q
  ```

---

## Stress shapes

Boards from this cohort that `card-perf` should bound and measure for trigger, layer, payment, or numeric growth:

1. **Cloud, Midgar Mercenary + attached Equipment stack**
   - **Step:** Combat damage / dies / ETB trigger collection (`additional_trigger_times`, `snapshot_lookback_sources`).
   - **Growth axis:** `E` attached Equipment × `C` equipped Cloud copies (via nonlegendary copy) scales trigger occurrences multiplicatively (`(1 + C) * E` triggers queued simultaneously) and exercises `matches_static_scope(AttachedToThis)` during pre-departure LKI snapshots.
2. **Ether mana payment search with multiple Ethers**
   - **Step:** Spell casting / payment offer generation (`payment_sources`, `ManaModel` search).
   - **Growth axis:** `K` untapped Ethers on the battlefield alongside lands, each carrying `source_departure = Some(How::Exiled)` and `unverified_suffix = true` (forcing non-automatic evaluation), plus `K` active `YouCastSpell` delayed triggers checked on every `SpellCast` event.
3. **Cid, Timeless Artificer (any-number deck) + graveyard Artificers**
   - **Step:** Layer evaluation (`LayerBoard` rebuilds) on board and graveyard mutations.
   - **Growth axis:** `N` Cids on the battlefield × `M` Artifact creatures/Heroes × `G` Artificer cards in graveyard; verifies graveyard-count caching/invalidation does not rescan on unrelated board writes.
4. **Live-count statics & CDAs (`Snow Villiers`, `Xande, Dark Mage`, `Adelbert Steiner`, `Gaelicat`, `Scorpion Sentinel`, `Gigantoad`)**
   - **Step:** Continuous layer evaluation and off-battlefield CDA reads (`Snow Villiers` in hand/graveyard/library).
   - **Growth axis:** Repeated token/land/graveyard churn triggering `LayerBoard` rebuilds across multiple dynamic count predicates.
5. **Bartz and Boko + Bird swarm**
   - **Step:** ETB resolution (`Effect::DealDamage` multi-source `EventBatch`).
   - **Growth axis:** `B` other Birds generating `B` simultaneous `ProposedEvent::Damage` entries with distinct source IDs and per-source power evaluation, interacting with damage replacements/prevention.
6. **Aerith Gainsborough / Minwu, White Mage + lifelink swarm**
   - **Step:** Combat damage commitment (`lifelink_gains` batching -> `GainsLife` triggers).
   - **Growth axis:** `L` distinct lifelink attackers producing `L` separate `LifeChange` events, firing `L` triggers that each place counters across `C` Clerics (or grow Aerith before an LKI-preserving board wipe).
7. **Jumbo Cactuar (+9999) & Tifa Lockhart (repeated power doubling)**
   - **Step:** Combat damage / repeated landfall triggers + policy observation encoding.
   - **Growth axis:** Extreme power magnitudes (`10,000+` and `2^k` doubling) exercising saturating `i32` arithmetic and signed-log / numeric observation scaling (`tests/model/test_input_scales.py`).
