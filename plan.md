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

### Card-batch handoff check record (tested commit: `9260424d7`)

- `CARGO_BUILD_JOBS=2 uv run --no-sync python scripts/build_managym_extension.py` — **PASS** (release extension rebuilt and atomically installed)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib -- flow::mana flow::layers flow::resolution --test-threads=2)` — **PASS** (302/302)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test fin -- ether cid bartz self_destruct nibelheim judgment_bolt slash_of_light --test-threads=2)` — **PASS** (13/13)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test conformance_tests -- --test-threads=2)` — **PASS** (5/5)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test catalog scryfall:: -- --test-threads=2)` — **PASS** (15/15)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests oracle_rulings -- --test-threads=2)` — **PASS** (1/1)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings -- --nocapture --test-threads=2)` — **PASS** (2/2)
- `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib state_edit -- --test-threads=2)` — **PASS** (25/25)
- `uv run --no-sync python -m pytest tests/infra/test_check_scryfall.py tests/infra/test_card_coverage_audit.py tests/infra/test_context_docs.py -q` — **PASS** (62/62)
- `uv run --no-project python scripts/rulings_census.py --set fin` — **PASS** (261 cards: 179 with 829 rulings, 82 with none; ledger rows: 774 tested, 0 ignored, 13 needs, 42 out-of-scope; 0 missing, 0 stale)
- `uv run --no-sync python -m pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q` — **PASS** (18/18)
- `uv run --no-sync python -m pytest tests/model/test_input_scales.py -q` — **PASS** (14/14)

---

## Review targets

All review targets met on `90b2cde1a` (native extension rebuilt and all 5 Academy fixtures refreshed against post-merge catalog digests; all 13 previously failing Academy tests plus full cross-consumer and Rust handoff suites pass). None remaining.

---

## Deferred findings

Below-bar items for `ship-review` / separate follow-ups:

- `managym/src/flow/mana.rs:7016` (`followup_probe`, pre-existing non-mana activated ability helper) checks `ability.sacrifices_source()` instead of `ability.source_leaves()`.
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

---

## Card-perf results (tested commit: `90b2cde1a` vs branch base `0d51f8883`)

**Route: `optimize`** — branch-base `bench_steps` and `bench_search` have **no regression** (-0.06% and -0.17% retired instructions, identical digests), and 5 of 7 FIN 5 stress shapes scale linearly, but **2 new-card boards scale superlinearly** (`ether-mana-search` and `cid-artificer-layers`), both with clear, targeted fixes.

### 1. Uninstrumented release `bench_steps` & `bench_search` vs branch base

Measured on the same Apple Silicon macOS host (8 cores, 16 GiB RAM) with `/usr/bin/time -l` retired instructions and isolated release builds (no `--features benchmark`).

| Workload | Base (`0d51f8883`) | HEAD (`90b2cde1a`) | Delta | Digest match |
|---|---:|---:|---:|---|
| `bench_steps` retired instr (ABBA mean, 2×512 games, 113,735 steps) | `35,970,011,659` (`35.991B` / `35.949B`) | `35,948,028,155` (`35.968B` / `35.928B`) | **-0.06%** | Yes (`4384023519714133525`) |
| `bench_steps` throughput / max RSS | `31,791` steps/s (`44.8 MB`) | `32,051` steps/s (`45.0 MB`) | +0.82% | — |
| `bench_search` retired instr (3 seeds × 40 decisions, 22,016 sims) | `806,811,749,169` | `805,436,818,729` | **-0.17%** | Yes (all 3 seeds & BLAKE3) |
| `bench_search` wall total / worst / cycles / max RSS | `73.306 s` / `1.589 s` / `220.07B` / `44.8 MB` | `74.109 s` / `1.612 s` / `222.23B` / `45.1 MB` | +1.10% wall / +0.98% cyc | Seeds: `5846306511490100383`, `6849724801651806960`, `874563612510166907` |

### 2. Stress shapes (`managym/examples/bench_states/fin_history.rs`)

All 7 boards added in `managym/examples/bench_states/fin_history.rs` and measured with `bench_states` (`--release --features benchmark`) across sizes `4, 8, 16` (plus `32, 64` on the two superlinear boards):

#### Superlinear boards (to fix in `optimize`)

1. **`ether-mana-search` — `O(N^2)` bytes & time via unnecessary `CoupledSearch` forks (introduced by this branch)**
   - `priority / actions`: `0.114 / 0.166 / 0.319 / 0.653 ms` (`N=4,8,16,32`); allocated bytes `397 KB / 688 KB (x1.74) / 1,374 KB (x2.00) / 3,152 KB (x2.29)`; `coupled_forks: 16 / 24 / 40 / 72`; `boards: 6 / 10 / 18 / 34`.
   - `delayed-triggers / actions`: allocated bytes `183 KB / 344 KB (x1.88) / 767 KB (x2.23) / 2,031 KB (x2.65)`; `coupled_forks: 8 / 12 / 20 / 36`.
   - `priority / search` (4 worlds × 1 rollout × 4 steps): `16.75 / 29.82 / 75.77 ms` (`x1.78 / x2.54`); allocated bytes `58.4 / 111.8 / 246.2 MB` (`x1.91 / x2.20`); `coupled_forks: 2,130 / 3,517 / 6,253`.
   - **Root cause:** This branch allowed `Effect::CreateDelayedTrigger` in `ActivatedAbilityDefinition::is_mana_suffix_effect()` (`managym/state/src/card.rs`), while `Game::mana_suffix_life_delta()` (`managym/src/flow/mana.rs:3934`) returns `None` for `[Effect::CreateDelayedTrigger { .. }]`. That sets `facts.unverified_suffix = true` (`mana.rs:4075`) and forces `upfront_mutates()` (`managym/src/flow/mana/coupled.rs:452`) to return `true`, sending every Ether activation through `CoupledSearch` with full `Game` clones (`O(N)` forks × `O(N)` clone size = `O(N^2)`).
   - **Targeted fix:** `Effect::CreateDelayedTrigger` does not mutate life, permanents, counters, or mana supply during payment (it only registers a delayed trigger that fires after a spell finishes casting), and `Ether` already remains non-automatic (`automatic = false`, priority float offered, never auto-tapped silently) via `source_departure.is_some()` and `mana_activation_has_side_effects()`. Classifying `[Effect::CreateDelayedTrigger { .. }]` as a verified non-mutating suffix (`Some(0)` life delta in `mana_suffix_life_delta`, or equivalent predicate in `mana.rs` / `coupled.rs`) eliminates all `coupled_forks` on Ether boards while keeping `automatic = false` and exact priority-float / cast-payment semantics.

2. **`cid-artificer-layers` — `O(N^2)` in `LayerBoard` rebuilds**
   - `priority / characteristics` (`N=4,8,16,32,64`): `0.006 / 0.011 (x1.89) / 0.028 (x2.61) / 0.085 (x3.08) / 0.303 ms (x3.56)` (same quadratic curve on `after-cycle`, `after-land`, and `triggers`).
   - **Root cause:** `Cid, Timeless Artificer`'s anthem applies `Modification::ModifyPt { power: artificers, toughness: artificers }` across all controlled Artifact creatures and Heroes, where `artificers = count(battlefield Artificers) + count(graveyard Artificers)`. In `managym/src/flow/layers.rs:3073-3082` (`push_target`) and `2455-2490` (`push_target_instructions`), `evaluate_value` is called for both `power` and `toughness` **inside the per-target loop**, rescanning both the battlefield and the graveyard twice per affected permanent (`2 * N_targets * (N_board + N_graveyard) = O(N^2)`) even though neither `EffectValue` reads `ObjectSelector::Affected`.
   - **Targeted fix:** When a `SourcePlan`'s `ModifyPt` / `SetBasePt` `EffectValue` does not read `ObjectSelector::Affected`, evaluate it once per plan before iterating targets (and reuse when `power == toughness`), reducing `cid-artificer-layers` `characteristics` and `triggers` to `O(N)`.

#### Linear boards (clean across `N = 4, 8, 16`)

- **`cloud-equipment-triggers`:** `damage / step:damage` `0.022 / 0.035 / 0.051 ms`, `47k / 83k / 155k B` (x1.87), `triggers_found: 8 / 16 / 32`; `resolution / step:resolve` (Day of Judgment LKI) `0.028 / 0.031 / 0.041 ms`, `37k / 46k / 64k B` (x1.40), `boards: 3`; `characteristics` `0.002 / 0.002 / 0.003 / 0.005 ms` (4..32). (`order-triggers / search` `0.302 / 0.811 / 2.599 ms`, `0.76 / 1.95 / 5.69 MB` is inherent flat-MC `2N` trigger-order offers × board size.)
- **`fin-live-count-statics`:** `characteristics` `0.006 / 0.007 / 0.010 / 0.016 ms` (4..32); `actions` `0.008 / 0.010 / 0.016 / 0.028 ms` (4..32); `priority / search` `4.64 / 6.67 / 13.48 MB` (x2.02).
- **`bartz-bird-damage`:** `resolution / step:resolve` `0.023 / 0.029 / 0.044 ms`, `63k / 107k / 202k B` (x1.89), `allocations: 112 / 157 / 243`; `priority / search` `0.579 / 0.678 / 0.804 ms`, `1.14 / 1.48 / 2.26 MB` (x1.53).
- **`aerith-minwu-lifelink`:** `damage / step:damage` `110k / 189k / 360k B` (x1.90), `trigger_sources: 24 / 40 / 72`, `triggers_found: 12 / 20 / 36`; `priority / search` `496k / 653k / 1,047k B` (x1.60). (`order-triggers / search` `0.369 / 0.680 / 1.660 ms`, `1.18 / 2.73 / 7.17 MB` is inherent `2(N+2)` trigger-order offers × board size.)
- **`cactuar-tifa-power`:** `damage / observe` `0.015 / 0.019 / 0.029 ms` (`25k / 37k / 63k B`); `damage / step:damage` `0.016 / 0.017 / 0.025 ms` (`27k / 38k / 60k B`); `damage / search` `0.455 / 0.501 / 0.624 ms` (`792k / 825k / 893k B`) at `10,000` and `65,536` power.

---

## Engine-measure profile & optimization plan (tested commit: `cd1bed932`)

**Scope (`card-perf` branch):** `cd1bed932` adds only `managym/examples/bench_states/fin_history.rs` on top of `90b2cde1a` (identical engine/card code). Reusing the `90b2cde1a` vs branch base `0d51f8883` uninstrumented release baseline above (`bench_steps` `-0.06%`, `bench_search` `-0.17%` retired instructions, all digests matching `managym/perf/baseline.json`).

### Uninstrumented release verification & CPU profiles

- **`bench_steps` (uninstrumented release, `cd1bed932`):** `113,735` steps, `31,573.3` steps/s, `35,972,873,733` retired instructions, `10.73B` cycles, `45.0 MB` max RSS, digest `4384023519714133525` (exact match to base `35.97B` and `baseline.json`).
  - `sample` CPU profile (3s @ 1ms): top leaf symbols are pre-existing global engine work (`_platform_memmove` 117, `Observation::populate_permanents` 116, `layers::evaluate_board` 65, `Game::priority_action_space` 65, `mi_free` 49, `Observation::printed_characteristics_data` 42, `mi_malloc_aligned` 42, `Observation::player_data` 37, `CardPredicate::matches_node` 27). **Zero branch-introduced symbols** appear in the profile; existing stress states (`diverse-mana`, `attachments`, `triggers`, `diverse-statics`) also show no branch regression. Pre-existing global hotspots are already tracked under the `engine` wave (`MTG-783`, `MTG-762`, `MTG-776`), so only the **2 superlinear new-card paths** are planned here.

- **`ether-mana-search` (`bench_states --sizes 4,8,16,32`, `cd1bed932`):**
  - `priority / actions`: `0.112 / 0.167 / 0.319 / 0.700 ms`; `coupled_forks: 16 / 24 / 40 / 72`; `boards: 6 / 10 / 18 / 34`; `allocated_bytes: 397 KB / 688 KB (x1.74) / 1,374 KB (x2.00) / 3,152 KB (x2.29)`.
  - `delayed-triggers / actions`: `0.049 / 0.083 / 0.195 / 0.437 ms`; `coupled_forks: 8 / 12 / 20 / 36`; `allocated_bytes: 183 KB / 344 KB (x1.88) / 767 KB (x2.23) / 2,031 KB (x2.65)`.
  - `priority / search` (4w × 1r × 4 steps): `16.59 / 30.15 / 75.77 / 171.69 ms`; `coupled_forks: 2,130 / 3,517 / 6,253 / 11,725`; `allocated_bytes: 58.4 / 111.8 / 252.1 / 643.1 MB`.
  - `sample` CPU profile at `N=32` (359 samples): call graph is dominated by `mana_ability_actions_with -> PaymentModel::payable -> CoupledPayment::search -> CoupledSearch::{after,visit,fund_upfront}`; top leaves are `_platform_memmove` (38), `Vec::clone` (25), `mi_free` (10), `drop_in_place<ObjectForm>` (9), `drop_in_place<Permanent>` (9), `mana_parts` (9), `evaluate_board` (8), `Game::clone` (7), `Object::clone` (5), `drop_in_place<DerivedCache>` (5).

- **`cid-artificer-layers` (`bench_states --sizes 4,8,16,32,64`, `cd1bed932`):**
  - `priority / characteristics`: `0.0065 / 0.0116 (x1.79) / 0.0279 (x2.40) / 0.0883 (x3.17) / 0.3197 ms (x3.62)` (`boards: 1` at every size; identical quadratic curve on `after-cycle`, `after-land`, and cold `triggers`).
  - `sample` CPU profile at `N=64`: call graph is dominated by `Eval::instruction_range -> read_bound_value -> <LayerValueEnv as ValueEnv>::objects`; top leaves are `CardPredicate::matches_node` (64), `LayerValueEnv::objects` (18), `CardPredicate::matches_printing_with_source` (16), `_platform_memcmp` (12), plus per-card predicate-AST inspection inside `card_matcher` (`reads_graveyard_arrival` 10, `reads_power` 9, `matches_source_relation` 8, `reads_source` 7, `reads_mana_value` 5).

### Completed optimization slices

- **Optimization Slice 1 (done: `790c25583`):** Added `is_non_payment_delayed_trigger_suffix` in `managym/src/flow/mana.rs` and wired it into `mana_suffix_life_delta`, `payment_sources`, and `managym/src/flow/mana/coupled.rs::upfront_mutates`, keeping `TappedForMana` suffixes coupled, `automatic = false`, and departure-observer coupling (`The Darkness Crystal`) intact. Debug tests pass (`flow::mana` 153/153 incl. `delayed_trigger_mana_suffix_coupling_respects_event_and_departure_observers`, `fin ether` 6/6). `bench_states ether-mana-search` (`N=4,8,16,32`, `--release --features benchmark`): `coupled_forks` `16..72 -> 0` (search `2,130..11,725 -> 0`), `priority / actions` `0.661 -> 0.044 ms` (15.1x) and `3,078 -> 49.7 KB` (61.9x at `N=32`, linear), `delayed-triggers / actions` `0.371 -> 0.019 ms` (19.7x) and `1,983 -> 24.7 KB` (80.2x at `N=32`), `priority / search` `137.6 -> 9.48 ms` (14.5x at `N=32`), identical action counts (`12/16/24/40` and `10/12/16/24`).
- **Optimization Slice 2 (done: `f059215d0`):** Replaced per-target `LayerValueEnv::push_target_instructions` in `managym/src/flow/layers.rs` with stack-backed lazy `PlanLayerParts` (resolving target-independent `ModifyPt`/`SetBasePt` parts once on the first matching recipient with `affected: None`, reusing `power` for `toughness` when equal, falling back per target when `operation_reads_affected`), and hoisted `zone_predicates` + `card_matcher` out of `for card in game.state.zone_cards(zone, owner)` in `LayerValueEnv::for_each_object`. Debug tests pass (`flow::layers` 2/2 incl. `hoisted_and_affected_pt_statics_preserve_per_target_characteristics` under debug independent oracle, `fin cid` 1/1). `bench_states` (`--release --features benchmark`): exact digest match on `cid-artificer-layers` (`970f2b45e3902bda28fc166d99a2a350fcb733c3906bbbafa3a6aeb78ad29319`) and `fin-live-count-statics` + `diverse-statics` (`11abd507574e304bcbf6db0eb35a3ee451a21b5b85f7f5f17875844b4e85594a`); `cid-artificer-layers` `priority / characteristics` (`N=4..64`) `0.0069 / 0.0141 / 0.0284 / 0.0890 / 0.4472 ms -> 0.0050 / 0.0042 / 0.0061 (x1.47) / 0.0093 (x1.52) / 0.0164 ms (x1.75)` (**27.3x faster** at `N=64`, linear `O(N)`), `after-cycle` `0.348 -> 0.016 ms` (21.3x), `after-land` `0.339 -> 0.017 ms` (20.3x), `fin-live-count-statics` `N=32` `0.0161 -> 0.0130 ms` (1.24x).
- **Post-optimization uninstrumented release verification (`f059215d0`, `/usr/bin/time -l`, contended host):**
  - `bench_steps`: `113,735` steps, `capped: 0`, `36,220,066,800` retired instructions (`+0.70%` vs pre-`#863` base `35.97B`), `44.8 MB` max RSS, digest `4384023519714133525` (**exact match** to `managym/perf/baseline.json`).
  - `bench_search`: `806,347,134,206` retired instructions (`-0.06%` vs base `806.81B`), `44.5 MB` max RSS, all 3 seed digests (`5846306511490100383`, `6849724801651806960`, `874563612510166907`) **exact match** to `managym/perf/baseline.json`.
  - All planned optimization slices complete; ready to advance.

---

## Engine-performance review (`f059215d0`, decision: `advance`)

### What held

- **Uninstrumented release `bench_steps` (same-machine ABBA vs pre-optimization `6e5eeb1c5` on the same merged base `38a991afd`):**
  - Pre-opt (`6e5eeb1c5`): `36,631,910,064` / `36,665,706,317` -> mean `36.65B` retired instructions (`14.52B` cycles).
  - HEAD (`f059215d0`): `36,263,259,415` / `36,258,343,568` -> mean `36.26B` retired instructions (`14.35B` cycles) -> **-1.06% retired instructions** (`-388M`), `113,735` steps, `capped: 0`, `43.7–44.7 MB` max RSS, exact digest `4384023519714133525` (`managym/perf/baseline.json`). The `+0.70%` delta against pre-merge `0d51f8883` (`35.97B`) came from merging `38a991afd` on `main`, not from these optimizations.
- **Uninstrumented release `bench_search` (`f059215d0`):**
  - `801,470,569,185` (`801.47B`) retired instructions (`-0.66%` vs `0d51f8883` `806.81B`), `cap_hits: 0`, `44.2 MB` max RSS, exact match on all 3 seed digests (`5846306511490100383`, `6849724801651806960`, `874563612510166907`) and BLAKE3 score digests.
- **CPU profile (`sample`, 3s @ 1ms on warmed uninstrumented release `bench_steps`):**
  - Top leaves: `Observation::populate_permanents` (75), `_platform_memmove` (66), `Game::priority_action_space` (56), `layers::evaluate_board` (36, down from 65), `mi_free` (29), `mi_malloc_aligned` (29), `Observation::printed_characteristics_data` (24), `check_triggers_for_event` (21). Zero branch-introduced symbols; remaining global hotspots are already tracked under `MTG-783`, `MTG-762`, `MTG-776`.
- **`cid-artificer-layers` (`bench_states`, `N=4,8,16,32,64`, `6e5eeb1c5` vs `f059215d0`):**
  - **Bit-for-bit identical digest:** `77c7d9e5daa4f1cd1881bdf17c9c757bc44e73c86d37cdb54da7d6f430965951`.
  - Linear `O(N)` scaling at `N=64`: `after-cycle / characteristics` `0.5049 -> 0.0275 ms` (18.4x), `after-land / characteristics` `0.3407 -> 0.0182 ms` (18.8x), `after-land / triggers` `0.3603 -> 0.0168 ms` (21.5x), `priority / search` `77.03 -> 12.62 ms` (6.1x), `after-cycle / search` `60.87 -> 9.65 ms` (6.3x), `after-land / search` `62.00 -> 13.08 ms` (4.7x).
- **`ether-mana-search` (`bench_states`, `N=4,8,16,32`, `6e5eeb1c5` vs `f059215d0`):**
  - `coupled_forks` `2,130..11,725 -> 0` on `priority / search` (`279.5 -> 12.5 ms` at `N=32`, 22.3x; `boards: 5,732 -> 83`) and `923..4,149 -> 0` on `delayed-triggers / search` (`142.5 -> 7.9 ms` at `N=32`, 18.1x); allocations scale linearly (`priority / actions` `14.3 -> 50.9 KB`, `delayed-triggers / actions` `9.6 -> 25.3 KB`).
  - `characteristics,triggers,observe,vector,clone` match bit-for-bit (`9b3c3b2748aa810f35bbcfdc476a6bd2863a2f66eaf00c99186d48f60cae8998`). Combined `actions`/`search` `bench_states` digests move (`1b9d7c79... -> 720992cc...`) because `bench_states.rs:3328` hashes `payment.witness_digest` (`0` under `CoupledSearch` vs nonzero under pure `PaymentSearch`) and exiting accidental `CoupledSearch` aligns `Ether` with other uncoupled non-automatic sources (like Treasure) under `ManaFloats::Off` when `missing == 0`, while keeping `automatic = false`, `TappedForMana` suffixes coupled, and departure observers (`The Darkness Crystal`) coupled.
- **Other 5 FIN 5 stress boards (`N=4,8,16`, plus `fin-live-count-statics` allocations through `N=32`):** All linear; no hidden superlinear growth (`fin-live-count-statics` `step:activate` `28.6 -> 41.5 -> 58.0 KB`, `characteristics` `2.5 -> 3.1 -> 4.8 KB`).
- **Debug invariants & semantic audit (`f059215d0`):** Debug tests pass (`flow::mana` 153/153, `flow::layers` 2/2 under independent debug oracle, `fin ether` 6/6, `fin cid` 1/1). Verified `mana.rs:6465` only reads `DelayedTriggerEvent::TappedForMana` during mana payment, `capture_bindings` is read-only, and `PlanLayerParts` / `operation_reads_affected` preserve per-target `ObjectSelector::Affected` evaluation and single-controller `instruction_range` invariants.

### What was ruled out / deferred

- **No further optimization pass warranted:** Both superlinear branch boards are now linear with 5–22x end-to-end speedups, curated `bench_steps` retired instructions dropped `-1.06%` on the same base, `bench_search` is `-0.66%` with matching digests, and CPU profiles show zero branch-introduced hotspots.
- **Ruled out:** Hoisting an empty-zone guard ahead of `self.card_matcher(first)` in `LayerValueEnv::for_each_object` (`managym/src/flow/layers.rs:2631`) — does not show up in CPU profiles; pre-existing global hotspots (`Observation::populate_permanents`, `priority_action_space`, `evaluate_board`, `mi_malloc`/`memmove`) are already tracked in `MTG-783`, `MTG-762`, `MTG-776`.
- **Deferred to CI:** Dedicated GitHub runner Engine Budget comparison (`.github/workflows/engine-budget.yml`).
