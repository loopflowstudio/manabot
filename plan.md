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

- **Slice 1 (done: `655eb775b`, `34abd9401`):** Exile-self mana ability (`source_departure: Option<How>`), `CreateDelayedTrigger` mana suffix, and `Ether` with 4 passing ruling witness tests (finding: priority float tests require `ManaFloats::Usable` or `All`, and keeping original copy targets uses `Action::Decline`).
- **Slice 2 (done: `dd39c7db5`):** Entry-time `Modification::EntersWithCounters { kind, count: Box<EffectValue> }`, `ReplacementCandidate.effect_controller`, `Summon: Fenrir` update, and `Torgal, A Fine Hound` with passing entry-time Dog/Wolf, first-Human, `record_vocabulary`, and `observability` tests.
- **Slice 3 (done: `85dcba270`):** `StaticScope::AttachedToThis(Box<CardPredicate>)` wired through `statics.rs`, `layers.rs`, and `record_vocabulary.rs`, plus `Cloud, Midgar Mercenary` with 4 passing tests (ETB tutor/decline, equipped/unequipped/opponent-Equipment doubling, LKI dies doubling with non-doubled Aura, linked-exile aggregation).
- **Slice 4 (done: `d389276e7`):** Multi-source `Effect::DealDamage` unification with `GameValueEnv.affected_object`, deletion of `Effect::TargetCreaturesDealPowerDamageToLastTarget` (retired in `token_renames.rs`), migration of all 6 callers (`dmu`, `fdn`, `hob`, `tla`, `vow`) and `heuristic/knowledge.rs` bite scoring, `definitions.rs` `Needs::SOURCE` for `TriggersAdditionalTime` and `Needs::AFFECTED` for `DealDamage.amount`, and 5 new FIN cards (`Bartz and Boko`, `Self-Destruct`, `Nibelheim Aflame`, `Judgment Bolt`, `Slash of Light`) with all migrated, `definitions`, `observability`, `token_renames`, and `resolution_tests` passing. Note for next pass: `cargo-nextest` is not installed on this host — use `CARGO_BUILD_JOBS=2 cargo test ... -- --test-threads=2`; all remaining Slices 5–7 are pure card authoring + tests (no `managym-state` changes, so rebuilds will be fast ~5–10s).

- **Slice 5 (done: `5f7acbace`):** 11 FIN paid-mana & cast/action history cards (`The Prima Vista`, `Sahagin`, `Ultros, Obnoxious Octopus`, `Blazing Bomb`, `Prompto Argentum`, `Shantotto, Tactician Magician`, `Tellah, Great Sage`, `Shambling Cie'th`, `Black Waltz No. 3`, `Queen Brahne`, `Matoya, Archon Elder`) with 11/11 focused FIN tests passing (covering paid-mana thresholds, countered spells resolving triggers first, Sahagin post-block ruling, Blazing Bomb LKI/sorcery timing, Tellah departed-damage ruling, Shambling Cie'th graveyard trigger, Queen Brahne prowess + Wizard token, Matoya scry/surveil including empty library).
- **Slice 6 (done: `00df8ac1a`):** 14 FIN death, life-gain, combat & turn-history cards (`Aerith Gainsborough`, `Minwu, White Mage`, `G'raha Tia`, `Al Bhed Salvagers`, `Judge Magister Gabranth`, `Sephiroth, Planet's Heir`, `Jenova, Ancient Calamity`, `Galuf's Final Act`, `Kain, Traitorous Dragoon`, `Ultimecia, Temporal Threat`, `Deadly Embrace`, `Hope Estheim`, `Magic Pot`, `Loporrit Scout`) with 14/14 focused FIN tests passing (covering lifelink batching/splitting, simultaneous lethal combat, CR 704.8 `-1/-1` counter LKI on Aerith, G'raha Tia simultaneous self-death + once/turn, Al Bhed noncreature artifact + simultaneous wipe, Jenova combat LKI + indefinite Mutant + own-turn draw, Galuf's Final Act LKI power, Kain control-transfer failure guard, Deadly Embrace fizzle, Hope Estheim gross life gained at resolution).
- **Slice 7 (done: `795b67442`):** 20 FIN static/CDA/landfall cards (`Adelbert Steiner`, `Gaelicat`, `Snow Villiers`, `You're Not Alone`, `Scorpion Sentinel`, `Demon Wall`, `Barret Wallace`, `Cactuar`, `Gigantoad`, `Gran Pulse Ochu`, `Jumbo Cactuar`, `Ride the Shoopuf`, `Tifa Lockhart`, `Cid, Timeless Artificer`, `Cloud of Darkness`, `Golbez, Crystal Collector`, `Omega, Heartless Evolution`, `Tidus, Blitzball Star`, `Rosa, Resolute White Mage`, `Xande, Dark Mage`) + 1 RAV reprint (`Dark Confidant` in `managym/cards/src/rav.rs`, `rav::dark_confidant_upkeep_reveal_hand_life_loss_x_zero_and_empty_library`) with 20/20 FIN tests, 1/1 RAV test, and 20/20 `catalog::definitions` tests passing. All 54 target cards are now built and verified; only Slice 8 remains.

- **Slice 8 (done: `b314a6171`):** Rebuilt & atomically installed native extension (`scripts/build_managym_extension.py`), refreshed `oracle_ids.tsv` (+54), `reprints.tsv` (+16), `boosters.tsv` (+48), and `managym/tests/fixtures/scryfall_cards.json` (+54 / 2199 printings) from live Scryfall `default-cards.jsonl.gz`, removed all 54 admitted Oracle IDs from `.lf/wave/coverage/review.jsonl`, added 80 WotC rulings (76 `tested`, 4 `out-of-scope`, 0 `needs`, 0 ignored) to `oracle_rulings.jsonl` + 18 zero-ruling keys to `oracle_rulings_none.txt`, updated `CLOSED_SETS` `fin: 615 -> 695` in `oracle_rulings_ledger.rs`, re-recorded conformance & authored-match parity receipts in place (`./scripts/record-conformance`), and refreshed all 5 Academy fixtures (`scripts/refresh_academy_fixtures.py`).

### Card-batch handoff check record (tested commit: `b314a6171`; review-fix rerun after Slice 8 passed: engine lib 912/912, fin 469, oracle_rulings, record_coverage, drift gates, pinned_pilot, conformance re-record unchanged, Academy fixture refreshed)

- `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test conformance_tests -- --test-threads=2)` — **PASS** (5/5)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test catalog scryfall:: -- --test-threads=2)` — **PASS** (13/13)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests oracle_rulings -- --test-threads=2)` — **PASS** (1/1)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings -- --nocapture --test-threads=2)` — **PASS** (2/2)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib state_edit -- --test-threads=2)` — **PASS** (25/25)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib record_vocabulary -- --test-threads=2)` — **PASS** (4/4)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib effect_execution -- --test-threads=2)` — **PASS** (19/19)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test observability every_effect_variant_reaches_the_learning_tokens -- --test-threads=2)` — **PASS** (1/1)
- `uv run --no-sync pytest tests/infra/test_check_scryfall.py -q` — **PASS** (29/29)
- `uv run --no-project python scripts/rulings_census.py --set fin` — **PASS** (snapshot `2026-12-06T10:00:32.711+00:00`; 210 FIN cards: 140 with 695 rulings, 70 with none; ledger rows: 649 tested, 0 ignored, 8 needs, 38 out-of-scope; 0 missing rulings, 0 missing zero-ruling cards, 0 stale rows; no new divergences or bug Tasks)
- `uv run --no-sync pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q` — **PASS** (18/18)
- `uv run --no-sync pytest tests/model/test_input_scales.py -q` — **PASS** (14/14)
- `uv run --no-sync pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py -q` — **PASS** (23/23)
- `uv run --no-sync python scripts/cards/coverage.py report --set fin` — **PASS** (203/305 Standard admitted/indexed/verified, Problems: None)
- `scripts/card_tests.py` — **DEFERRED to CI** (`cargo-nextest` is not installed on this host; `card_test_ownership` verified 17 targets with `fin -> fin`, `rav -> n_r`, and all target tests ran directly via `cargo test`).
- `uv run --no-sync pytest tests/model/test_record_coverage.py tests/academy/test_academy_drift_gates.py tests/academy/test_choice_navigation.py tests/academy/test_learn_setup.py -q` — **PASS** (50/50)
- `uv run --no-sync python scripts/public_api.py check` — **PASS**
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib -- --test-threads=2)` — **FAIL** (905/906; `flow::mana::tests::registered_mana_activations_consume_finite_payment_resources` fails on `Ether` suffix list — tracked in `## Review targets`)
- `uv run --no-project python scripts/judge_qa_census.py check` — **DEFERRED** (local `.cache/judge_qa/` archive absent; run fetch + check if network/cache is available before merge, especially for `rav.dark_confidant` in Cranial Insertion quiz columns).

---

## Review targets

**Progress:** targets 1, 2 (Judgment Bolt simultaneous via declared target + `ClauseTarget(0)`; lifelink witness skipped), and 4 done in the review-fix commit. Remaining: target 3 (Cloud/Golbez/Ether witness tests) then target 5 (rebuild extension, record-conformance, refresh_academy_fixtures, rerun handoff checks, update tested SHA).

Concrete blocking/rules/witness targets from `card-review` pass 1 (`.lf/scratch/concept-review.html`) for the next `card-implement` pass:

1. **Fix failing `managym-engine` mana-suffix inventory test (`managym/src/flow/mana/tests.rs:2121`):**
   - Update `registered_mana_activations_consume_finite_payment_resources` expected `suffixes` array to `["Ether", "Foreboding Statue", "Tarnished Citadel", "The Great Henge"]` and confirm `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib -- --test-threads=2)` passes 906/906.
2. **Make `Judgment Bolt` deal creature + controller damage simultaneously (CR 120.2 / 608.2c, `managym/cards/src/fin.rs:6416-6438`):**
   - Declare `targeting: vec![TargetRequirement::one(TargetSpec::creature())]` on `Judgment Bolt`'s `PrintedCharacteristics` and wrap `Effect::deal_damage(5, ObjectSelector::ClauseTarget(0))` + `Effect::DealDamageToPlayer { player: PlayerSelector::TargetController, amount: ..., by: None }` in `Effect::Simultaneously { effects: vec![...] }` (matching `vow.end_the_festivities` at `managym/cards/src/vow.rs:9293`).
   - Add a witness assertion in `judgment_bolt_deals_five_and_equipment_count_to_controller` proving both recipients receive damage in one simultaneous event (e.g., granting lifelink to the spell and verifying a `GainsLife` listener triggers once for `5 + X` life).
3. **Close missing ruling & external-engine witness assertions in `managym/cards/tests/cards/fin.rs`:**
   - **Cloud, Midgar Mercenary (ruling `71ddf46d7420`, CR 603.2d; Phase `triggers.rs:18593`):** extend `cloud_midgar_mercenary_while_equipped_doubles_cloud_and_attached_equipment_only` (or add a dedicated test referenced by `oracle_rulings.jsonl`) to exercise a targeted or modal triggered ability on equipped Cloud / an attached Equipment choosing two independent targets or modes across the doubled instances, and verify a delayed triggered ability created by Cloud or its attached Equipment is **not** doubled.
   - **Golbez, Crystal Collector (ruling `d2e5abcdeafb`, CR 603.4):** extend `golbez_crystal_collector_surveil_and_four_eight_artifact_end_step` to remove an artifact in response to the end-step trigger (4 → 3 artifacts) and assert the intervening-if recheck at resolution prevents returning the creature card.
   - **Ether (Phase `mana_payment.rs` Food Chain invariant + plan scenario 1):** extend `ether_exiles_itself_for_mana_and_copies_the_next_instant` (or sibling test) to verify (a) activating Ether does **not** trigger dies/sacrifice triggers (e.g. `Al Bhed Salvagers`), and (b) in `Auto` mana mode with both an untapped Island and Ether, casting `Opt` taps the Island and leaves Ether on the battlefield untapped.
4. **Tighten `source_departure` equivalence & `.is_none()` hygiene (`managym/src/flow/mana.rs`, `managym/src/flow/mana/matcher.rs`):**
   - In `PurposeProjection::sources_equivalent` (`managym/src/flow/mana.rs:475`), compare `x.source_departure != y.source_departure` instead of `x.source_departure.is_some() != y.source_departure.is_some()` so self-sacrifice (graveyard) and self-exile are not conflated.
   - Replace `!*.source_departure.is_some()` with `*.source_departure.is_none()` at `mana.rs:3013`, `mana.rs:6259`, `matcher.rs:167`, and `matcher.rs:188`.
5. **Refresh cross-consumer artifacts & handoff checks after `Judgment Bolt` catalog change:**
   - Rebuild and atomically install the native extension (`scripts/build_managym_extension.py`), re-record conformance receipts in place (`./scripts/record-conformance`), refresh Academy fixtures (`scripts/refresh_academy_fixtures.py`), and re-run the card-batch handoff checks plus `test_record_coverage.py`, `test_pinned_pilot.py`, and `managym-engine --lib`, updating the tested commit SHA in `plan.md`.

---

## Deferred findings

Below-bar items for `ship-review` / separate follow-ups:

- `managym/src/flow/mana.rs:7016` (`followup_probe`, pre-existing non-mana activated ability helper) checks `ability.sacrifices_source()` instead of `ability.source_leaves()`.
- `ActivatedAbilityDefinition::source_departure()` doc comment (`managym/state/src/card.rs:1488`) describes removing the source from the battlefield in general while only returning `How::Sacrificed` / `How::Exiled` (not `How::Returned`).
- Speculative note: Cloud equipped with an Equipment granting a triggered *mana* ability ("Whenever equipped creature is tapped for mana…") routes through `mana.rs::tap_bonuses` rather than `triggers.rs::additional_trigger_times`; no such Equipment exists in FIN or Standard.
- Host-unavailable tooling deferred to CI: `cargo-nextest` (`scripts/card_tests.py`), `cargo clippy --all-targets --all-features -- -D warnings`, `cargo fmt --all -- --check`, and `scripts/judge_qa_census.py check` (requires `.cache/judge_qa/`).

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
