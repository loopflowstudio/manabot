# MTG-714 — FIN 4: Equipment, Attachments and Replacements

Current performance work is in [Engine measurement and next slice](#engine-measurement-and-next-slice).

Task: `MTG-714` (parent `MTG-708`: Final Fantasy closure).
Cohort: all 51 unbuilt FIN cards in `attachments` (35) and `replacements` (16).
Target files: `managym/cards/src/fin.rs`, `managym/cards/src/tokens.rs`, `managym/cards/tests/cards/fin.rs`.
Mechanic closure in `managym/tests/fixtures/mechanic_rulings.jsonl`: **`job-select`** (4 rulings: `702.182a`, `301.5c`, `702.6a`, `301.5c` multi-token).

## Engine Audit (51 Cards)

Audited every card's exact Oracle text against `managym/state/src/` and `managym/src/flow/`.

- **Waiting on another Task's authority: None.** `MTG-722` (started concurrently) refactors `StaticScope`, `EntryScope`, `EntryCopyScope`, and `SpendPredicate`; FIN 4 adds **zero** variants to those enums.
- **Ledger (`review.jsonl`) audit:** All 51 rows match their Oracle text and cohort obligations. No rows require pre-implementation reclassification; remove all 51 rows once admitted and tested.
- **New tokens in `managym/cards/src/tokens.rs`:** `token.frog` (1/1 green Frog; reuse first paper Frog token printing) and `token.all_colors_elemental` (2/2 WUBRG Elemental; `tfin`). `token.hero` and `token.treasure` already exist.
- **Unifications in this Task:**
  1. Unify `ReplacementEffect::ModifyLifeGain` to `{ who, multiplier, additional }` (default `multiplier = 1`, skipped on serde when 1) matching `ModifyCounters` and `ModifyMill`.
  2. Unify `Game::activations_prohibited` and `block_requirements` to read **both** continuous `Modification` records and `StaticRestriction` (`Restriction::CantActivateAbilities`, `Restriction::MustBeBlocked`), matching `cant_be_blocked` and `doesnt_untap`.
  3. Unify player-protection checks (`ProtectionFromEverything` and `ProtectionFromOpponents`) behind one authority `Game::player_protected_from(player, source_controller)` across damage, targeting, Aura cast/entry, and SBA.
  4. Unify `Effect::Attach`'s `attachment.is_this()` and `!attachment.is_this()` branches so both clear and populate `frame.moved` when `attach_permanent_to` changes hosts (CR 701.3b).
  5. Unify `ProposedEvent::CreateTokens` around a multi-spec batch `SmallVec<[(TokenSource, i32); 1]>` so `MultiplyTokens`, `ReplaceTokenCreation`, and `AddTokens` compose uniformly under CR 616.1.

### Card Classification

- **Composing on existing engine primitives (33 cards — after `job_select` uses `SelectCards` over `CreatedThisWay`):**
  - *Vehicles & Creatures (6):* Magitek Armor, Adventurer's Airship, Phantom Train, Tonberry, Item Shopkeep, Diamond Weapon.
  - *Sorceries, Auras & Crystals (3):* Evil Reawakened, Sleep Magic, The Earth Crystal.
  - *Non-Job Equipment & Equipment-synergy Creatures (8):* Lion Heart, Coral Sword, Ultima Weapon, Aettir and Priwen, Excalibur II, Buster Sword, Cloud, Planet's Champion, Beatrix, Loyal General (Cloud's `CostSubject::equip()` + `CostTarget::This` is already supported across `cost_modification.rs`, `targeting.rs`, `action.rs`, and `mana/preview.rs`).
  - *Job Select Equipment (16):* Monk's Fist, Warrior's Sword, Bard's Bow, Dragoon's Lance, Paladin's Arms, Machinist's Arsenal, Samurai's Katana, White Mage's Staff, Sage's Nouliths, Thief's Knife, Black Mage's Rod, Red Mage's Rapier, Dark Knight's Greatsword, Astrologian's Planisphere, Ninja's Blades, Summoner's Grimoire.
- **Needing shared engine mechanisms (18 cards):**
  1. Quina, Qu Gourmet (multi-spec token replacement; also interacts with all 16 Job Select Equipment)
  2. Ancient Adamantoise (damage redirection replacement + persistent marked damage across cleanup)
  3. Lightning, Army of One (player-scoped duration-bounded damage doubling + `ObjectSelector::TriggeringPlayer`)
  4. Stolen Uniform (control-change trigger + `Effect::Unattach` + `Condition::AttachedTo`)
  5. Zidane, Tantalus Thief (control-change trigger)
  6. Unexpected Request (`Effect::Unattach` + `Effect::Attach` `frame.moved`)
  7. Magitek Scythe (`Effect::Attach` `frame.moved` when `attachment.is_this()`)
  8. Zack Fair (departed-host `ObjectLki.attachments` + `ObjectSelector::AttachedTo` LKI fallback)
  9. The Masamune (event-scoped & emblem-covering `TriggersAdditionalTime` + static `Restriction::MustBeBlocked`)
  10. Stuck in Summoner's Sanctum (static `Restriction::CantActivateAbilities` including mana abilities)
  11. The Darkness Crystal (linked exile + simultaneous life gain in `ExileIfWouldDie` + `Target::ExiledCard`)
  12. The Water Crystal (`ProposedEvent::Mill` + `ReplacementEffect::ModifyMill`)
  13. The Wind Crystal (`ReplacementEffect::ModifyLifeGain.multiplier`)
  14. The Wandering Minstrel (`StaticAbility::EntersUntapped` / `ReplacementEffect::EntersUntapped`)
  15. Starting Town (`PlayerQuantity::TurnsTaken` backed by `TurnState::own_turn_round`)
  16. Absolute Virtue (`Modification::ProtectionFromOpponents` via `StaticAbility::ControllerHas`)
  17. Ultima, Origin of Oblivion (`CounterKind::Blight`, `EffectDuration::WhileAffectedHasCounter`, `Modification::LoseLandTypes`, `TriggeredManaAbility.produced`)
  18. Edgar, King of Figaro (`PlayerTurnHistory.flipped_coin`, `StaticAbility::FirstCoinFlipWins`)

*(Total: 33 + 18 = 51 cards.)*

---

## Shared Mechanisms

### 1. Multi-Spec Token Creation Replacement & Job Select Attachment Choice
- **Cards unlocked:** Quina, Qu Gourmet + all 16 Job Select Equipment under token replacements.
- **Engine precedents & tests:**
  - *Phase:* `crates/engine/src/game/replacement.rs` (`create_token_applier_emits_additional_token_spec_batch` L34076, `multiple_pure_token_doublers_commute_no_prompt` L34474, `token_doubler_and_creature_substitution_commute_no_prompt` L34580). Emits an additional token spec into the same logical batch so multipliers and substitutions compose in CR 616.1 order.
  - *Forge:* `forge-gui/res/cardsfolder/q/quina_qu_gourmet.txt` (`R:Event$ CreateToken` -> `DB$ ReplaceToken | Type$ AddToken | Amount$ 1 | TokenScript$ g_1_1_frog`).
  - *XMage:* `Mage.Sets/src/mage/cards/q/QuinaQuGourmet.java` (`CreateTokenEvent.getTokens()` map mutated in `replaceEvent`), `Mage/src/main/java/mage/abilities/keyword/JobSelectAbility.java`, `Mage.Tests/src/test/java/org/mage/test/cards/replacement/ChatterfangSquirrelGeneralTest.java` (`testChatterfang`, `testChatterfangOpponent`, `testChatterfangPlusAcademyManufactor`).
- **CR rule:** CR 614.1a, 614.5 (once per event), 614.6 (modified event retains tapped/attacking/delayed-trigger bindings), 616.1 (affected player orders replacements), 702.182a & 301.5c (Job select attaches to one chosen token if replacement creates multiple).
- **Single owner:** `ProposedEvent::CreateTokens` in `managym/src/flow/proposed_event.rs`; `ReplacementEffect::AddTokens { token: String, count: i32 }` in `managym/state/src/card.rs`.
- **Managym choice:** Change `ProposedEvent::CreateTokens` from one `(definition, count)` to `specs: SmallVec<[(TokenSource, i32); 1]>` (inline for the 99% single-token case, zero extra heap alloc on clones). `MultiplyTokens` multiplies every positive count in `specs`; `ReplaceTokenCreation` replaces matching entries; `AddTokens` appends `(Registered { key, base_pt: None }, count)` when total count > 0. All tokens in `specs` materialize in one simultaneous batch sharing `tapped`/`tapped_and_attacking` and populating `frame.created`. Job select composes as `CreateToken("token.hero", 1)` + `SelectCards(from: CanEquip { equipment: This, hosts: CreatedThisWay }, min: 1, max: 1, effects: [Attach(Selected)])` — auto-resolves with zero decision for 1 Hero, and offers complete choice when Quina adds a Frog or Doubling Season makes 2 Heroes.
- **Rust test scenarios:**
  1. Quina + 1-token creation -> 1 original + 1 Frog; Quina + 4-token creation -> 4 originals + 1 Frog (not 4 Frogs); 0-token creation -> 0 Frogs; opponent creating tokens -> 0 Frogs (`testChatterfangOpponent`).
  2. Quina + Doubling Season / Anointed Procession -> player chooses replacement order: `(1 Hero * 2) + 1 Frog = 2 Heroes + 1 Frog` vs `(1 Hero + 1 Frog) * 2 = 2 Heroes + 2 Frogs` (CR 616.1).
  3. Quina + Job select -> Hero + Frog created; controller chooses whether Equipment attaches to Hero or Frog (and Hero enters as 1/1 before attach: `job-select` n=1..4).
  4. Quina + tapped/delayed-sacrifice token creator (The Fire Crystal / Ancient Adamantoise) -> extra Frog enters tapped / is sacrificed at end step (CR 614.6).
  5. No infinite loop: Quina does not re-trigger on its own Frog (CR 614.5).

### 2. Damage Redirection, Persistent Marked Damage, and Duration-Bounded Damage Doubling
- **Cards unlocked:** Ancient Adamantoise, Lightning, Army of One.
- **Engine precedents & tests:**
  - *Phase:* `crates/engine/src/game/replacement.rs` (`durable_redirect_route_for_filter` L3411, `redirect_damage_event` L3502, `restriction_does_not_block_durable_redirect_shields` L29219, `damage_double_chaining_two_doublers` L32251, `prevention_shield_and_damage_doubler_prompt_for_order` L24599). Explicitly verifies CR 615.12 ("damage can't be prevented") does **not** suppress CR 614.9 redirection!
  - *Forge:* `forge-gui/res/cardsfolder/a/ancient_adamantoise.txt` (`S:Mode$ NoCleanupDamage`, `R:Event$ DamageDone | ValidTarget$ You,Permanent.Other+YouCtrl | ReplaceWith$ DmgMe`), `forge-gui/res/cardsfolder/l/lightning_army_of_one.txt` (`DB$ Effect | ReplacementEffects$ Stagger | Duration$ UntilYourNextTurn`), `forge-gui/res/puzzle/PS_FIN4.pzl` (Adamantoise carrying persistent marked damage across turns).
  - *XMage:* `AncientAdamantoise.java` + `AncientAdamantoiseTest.java::testDamageStays`, `PalisadeGiantTest.java::testRedirectDamage` (two redirectors -> affected player chooses order, only 3 damage dealt total), `LightningArmyOfOne.java`, `DamageEffectsTest.java::testDamageIsDoubledWithLifelink`.
- **CR rule:** CR 614.9 (damage redirection is a replacement, not prevention), CR 615.12 ("damage can't be prevented" leaves redirection intact), CR 616.1 (re-evaluate replacements on redirected target; player orders redirect + doubling + prevention), CR 514.2 (cleanup damage removal skipped while `KeepMarkedDamage` functions), CR 611.2a/b (Stagger persists after Lightning leaves, expires at controller's next turn).
- **Single owner:** `DamageTransform::RedirectToSource` & `StaticAbility::KeepMarkedDamage` in `managym/state/src/card.rs`; `Modification::DoubleDamageReceived` in `managym/state/src/effect.rs`; `ObjectSelector::TriggeringPlayer` in `managym/state/src/ability.rs`; evaluated in `managym/src/flow/proposed_event.rs` (`damage_replacement_candidates` / `apply_replacement`) and `managym/src/flow/damage.rs` (`clear_damage`).
- **Managym choice:**
  - `DamageTransform::RedirectToSource` returns `prevents() == false` (survives `DamageCantBePrevented`) and rewrites `ProposedEvent::Damage.target = ProposedDamageTarget::Object(candidate.identity.source)` only while source is still a live permanent on the battlefield (CR 614.9). Because `proposed_event.rs` re-evaluates candidates after each replacement, redirected damage picks up prevention/doubling/deathtouch/lifelink on Adamantoise and never fires combat-damage-to-player triggers.
  - `StaticAbility::KeepMarkedDamage` checked via `has_functioning_static` in `Game::clear_damage()` — if Adamantoise loses all abilities before cleanup, its marked damage clears normally.
  - `Modification::DoubleDamageReceived` on `Affected::Player(damaged_player)` with `controller = frame.controller` and `duration = EffectDuration::UntilYourNextTurn` (using `ObjectSelector::TriggeringPlayer` in `resolve_affected` so `frame.controller` stays Lightning's controller!). Checked in `damage_replacement_candidates` for damage to that player **or any permanent that player controls at damage time**. Stacks multiplicatively when applied twice (e.g., double strike -> 4x).
  - *Observability:* `Modification::DoubleDamageReceived` projects via existing player-effect fact rows + LLM text; `KeepMarkedDamage` & `RedirectToSource` serialize through catalog tokens & `record_vocabulary.rs`. Zero pinned-pilot impact.
- **Rust test scenarios:**
  1. Adamantoise redirects both player damage and other-permanent damage (combat & noncombat) to itself; trample excess to player also redirects to Adamantoise; combat-damage-to-player triggers do not fire when redirected.
  2. Adamantoise redirection STILL applies while "damage can't be prevented" is active (Phase `restriction_does_not_block_durable_redirect_shields`).
  3. Two Adamantoises (clone) on same side: affected player chooses order, total damage dealt once (XMage `PalisadeGiantTest::testRedirectDamage`).
  4. Deathtouch damage redirected from player to Adamantoise destroys Adamantoise on SBA; death trigger exiles Adamantoise and creates 10 tapped Treasures (and creates 10 tapped Treasures even if Adamantoise was exiled/removed from graveyard first).
  5. Marked damage persists on Adamantoise across cleanup (`AncientAdamantoiseTest::testDamageStays`), and IS cleared at cleanup if Adamantoise lost all abilities (Dress Down / Honest Work).
  6. Lightning first-strike combat damage triggers Stagger before regular combat damage -> regular combat damage in same combat is doubled; lifelink gains doubled life (`DamageEffectsTest`); permanent entering after Stagger is doubled; stays active after Lightning dies; expires at Lightning controller's next turn (not opponent's); two Stagger hits quadruple damage; Adamantoise + Stagger offers CR 616.1 order choice.

### 3. Control-Change Events/Triggers, `Effect::Unattach`, and `Effect::Attach` Movement Binding
- **Cards unlocked:** Zidane, Tantalus Thief, Stolen Uniform, Unexpected Request, Magitek Scythe.
- **Engine precedents & tests:**
  - *Phase:* `crates/engine/src/game/triggers.rs` (`trigger_cause_can_match_control_change` L18579, `cause_predicate_agrees_with_the_runtime_matcher_on_control_changes` L27775).
  - *Forge:* `forge-gui/res/cardsfolder/s/stolen_uniform.txt` (`DelayedTrigger | Mode$ ChangesController | ValidOriginalController$ You | IsPresent$ Card.IsTriggerRemembered+AttachedTo Creature.YouCtrl | Execute$ TrigUnattach`), `z/zidane_tantalus_thief.txt`, `u/unexpected_request.txt`, `m/magitek_scythe.txt` (`RememberAttached$ True`).
  - *XMage:* `StolenUniform.java` (note L680 comment warning that `Duration.EndOfTurn` cleanup expiry must fire `LOST_CONTROL` **before** the this-turn delayed trigger expires!), `ZidaneTantalusThief.java`.
- **CR rule:** CR 514.2 & 514.3a (cleanup expiry of EOT control change triggers abilities and grants cleanup priority + additional cleanup step), CR 603.4 (intervening-if checked at trigger AND resolution), CR 701.3b (attaching an attachment to what it's already attached to does nothing — "If you do" is false), CR 701.3d (unattach sets `attached_to = None`).
- **Single owner:** `Game::commit_control_change` in `managym/src/flow/zones.rs` (already the single authority for ALL control changes, called inside `end_turn_effects()` BEFORE `delayed_triggers` expire!). Emits `GameEvent::ControlChanged { object, permanent, from, to }`. New `TriggerCondition::ControlChanged { subject: TriggerSubject, from: Actor, to: Actor }` (and `TriggerSubject::Remembered` so `DelayedEvent::Whenever(ControlChanged { subject: Remembered, from: You, to: AnyPlayer })` reuses the shared trigger matcher!), `Effect::Unattach { what: ObjectSelector }`, and `Condition::AttachedTo { attachment: Box<ObjectSelector>, host: Box<ObjectSelector> }` (or `host_controlled_by` + `CardPredicate`).
- **Managym choice:**
  - `GameEvent::ControlChanged` is emitted from `commit_control_change` after `permanent.controller = controller` (not look-back: if an opponent steals Zidane himself, Zidane's controller is now the opponent, so "from you" is false and Zidane does not self-trigger!).
  - `end_turn_effects()` already runs `refresh_control_with` before `end_turn_modifiers()` clears `DelayedExpiry::ThisTurn`, so Stolen Uniform's cleanup control loss fires its delayed trigger and opens a CR 514.3a cleanup priority round automatically! Verify `DelayedFrequency::Once` with a false intervening-if does NOT consume the watcher if it never triggered (CR 603.4 / 603.7b).
  - Unify `Effect::Attach`: when `attachment.is_this()`, clear `frame.moved` and push `source` only when `attach_permanent_to` returns `true` (CR 701.3b).
  - `Effect::Unattach { what }` clears `permanent.attached_to = None` on each selected battlefield permanent (invalidating layers).
- **Rust test scenarios:**
  1. Stolen Uniform steals opponent's Equipment, attaches to your creature; at cleanup when EOT control expires, delayed trigger fires in cleanup (CR 514.3a) and unattaches Equipment from your creature.
  2. Stolen Uniform steals Equipment, then before cleanup you move it to opponent's creature (or unattach it) -> at cleanup intervening-if is false, does not trigger; if Equipment is still on your creature at trigger time but moved to opponent's creature in response -> intervening-if fails on resolution, stays attached!
  3. Zidane steals opponent's creature until EOT -> at cleanup opponent regains control from you -> Zidane triggers in cleanup and creates a Treasure token! Opponent stealing Zidane himself does NOT trigger Zidane; opponent stealing another permanent of yours DOES trigger Zidane.
  4. Unexpected Request: choosing to attach an Equipment creates delayed end-step unattach trigger (even if moved to another creature before end step, unattaches it); declining attachment creates no trigger; choosing an Equipment already attached to that creature (CR 701.3b) sets no `Moved` and creates no trigger.
  5. Magitek Scythe: accepting ETB attach grants first strike + must-be-blocked until EOT; declining grants neither; already-attached before ETB resolves grants neither (CR 701.3b).

### 4. Departed-Host Attached-Equipment LKI
- **Cards unlocked:** Zack Fair.
- **Engine precedents & tests:**
  - *Phase:* No direct FIN card precedent; uses standard LKI snapshot (`ObjectLki`).
  - *Forge:* `forge-gui/res/cardsfolder/z/zack_fair.txt` (`DB$ Attach | Choices$ Equipment.Attached`).
  - *XMage:* `ZackFair.java` (`source.getSourcePermanentOrLKI(game).getAttachments()` filtered to live permanents with subtype Equipment) + `ZackFairTest.java` (`test_NoEquip`, `test_OtherCountersToo`, `test_OneEquip`, `test_TwoEquip`).
- **CR rule:** CR 608.2h (last known information of sacrificed source), CR 301.5c/d (attach only live Equipment incarnations that can legally attach to target; opponent-controlled Equipment attached to Zack can still be attached to target creature you control).
- **Single owner:** `ObjectLki` in `managym/state/src/game_object.rs` (captured once in `Game::snapshot_permanent_lki` in `zones.rs`) + `ObjectSelector::AttachedTo` in `managym/src/flow/resolution.rs`.
- **Managym choice:** Add `#[serde(skip_serializing_if = "<[_]>::is_empty", serialize_with = "exact")] pub attachments: Box<[ObjectId]>` to `ObjectLki` (populated from `self.attachments(id)` right before departure; empty `Box<[]>` allocates zero bytes on the heap for unattached permanents!). In `ObjectSelector::AttachedTo(of)`, if `of` resolves to a departed object (`state.permanent_of(host)` is `None`), read `object_lki(host).attachments` and return only exact `ObjectId`s that are still live permanents (`self.state.permanent_of(att).is_some()`). Zack Fair's ability composes cleanly with `PutCountersFrom(This, ClauseTarget(0))` + `SelectCards(from: CanEquip { equipment: AttachedTo(This), hosts: ClauseTarget(0) }, min: 1, max: 1, effects: [Attach(Selected, ClauseTarget(0))])`.
- **Rust test scenarios:**
  1. `test_NoEquip`: Zack with +1/+1 counter and no Equipment -> target gets indestructible + +1/+1 counter.
  2. `test_OtherCountersToo`: Zack with +1/+1 and keyword/charge counters -> all counter kinds transfer.
  3. `test_OneEquip`: Zack with 1 Equipment -> auto-attaches to target creature.
  4. `test_TwoEquip`: Zack with 2 distinct Equipment -> player chooses which 1 attaches; other stays unattached (`ZackFairTest::test_TwoEquip`).
  5. Equipment attached to Zack that was destroyed/flickered before resolution (gone or new incarnation) is ineligible; opponent-controlled Equipment that was attached to Zack IS eligible and attaches while opponent keeps control.

### 5. Replacement Extensions: Mill, Life-Gain Multiplier, Linked Death-Exile + Exile Targeting, Enters Untapped, and Controller Turn Count
- **Cards unlocked:** The Water Crystal, The Wind Crystal, The Darkness Crystal, The Wandering Minstrel, Starting Town.
- **Engine precedents & tests:**
  - *Phase:* `replacement.rs`: `mill_matcher`/`mill_applier` (L7885), `opponent_mill_replacement_does_not_apply_to_controller` (L28426), `gain_life_replacement_doubles_via_multiply_expr` (L25245), `gain_life_replacement_offset_via_plus_expr` (L25291), `unless_quantity_turn_count_untapped_within_threshold` (L33253), `unless_your_turn_untapped_on_controllers_turn` (L33216).
  - *Forge:* `the_water_crystal.txt` (`R:Event$ Mill | ReplaceCount$Number/Plus.4`), `the_wind_crystal.txt` (`ReplaceCount$LifeGained/Twice`), `the_darkness_crystal.txt` (linked exile + life gain replacement + exile target), `the_wandering_minstrel.txt` (`R:Event$ Moved | ValidCard$ Land.YouCtrl | ReplaceWith$ ETBUntapped`), `starting_town.txt` (`HasPropertyActive` + `Count$YourTurns <= 3`).
  - *XMage:* `TheWaterCrystal.java`, `TheWindCrystal.java`, `TheDarknessCrystal.java` (`TargetCardInExile` + `TheDarknessCrystalPredicate`), `TheWanderingMinstrel.java` (`EnterUntappedAllEffect`), `StartingTown.java` (`isActivePlayer && getTurns() <= 3`), `ArchelosLagoonMysticTest.java`, `WouldDieExileInsteadTest.java`.
- **CR rule:** CR 701.13a–c (mill event & replacement before graveyard zone-moves), CR 614.1a/616.1 (affected player orders additive + multiplicative life gain, enters-tapped + enters-untapped, and competing death-exile replacements), CR 607.2a (linked abilities on exact permanent incarnation), CR 406.3 (face-down exiled cards have no characteristics), CR 101.4/500 (player's Nth turn of the game, including extra turns, false on opponent's turn).
- **Single owner:**
  - Mill: `ProposedEvent::Mill { player, count }` + `ReplacementEffect::ModifyMill { who, multiplier, additional }` in `proposed_event.rs` & `card.rs`.
  - Life gain: `ReplacementEffect::ModifyLifeGain { who, multiplier, additional }` (default `multiplier = 1`).
  - Linked death exile + simultaneous life gain + exile targeting: `ReplacementEffect::ExileIfWouldDie` gains `#[serde(default, skip_serializing_if = "Not::not")] linked: bool` and `#[serde(default, skip_serializing_if = "is_zero")] gain_life: i32` (executed as part of the replacement commit, NOT a reflexive trigger; life gain goes through `ProposedEvent::LifeChange` so Wind Crystal doubles it!); `Target::ExiledCard(ObjectId)` in `game_object.rs` + `TargetSpec.exiled_with_source: bool` (with `ZoneSet::single(ZoneType::Exile)`).
  - Enters untapped: `ReplacementEffect::EntersUntapped` + `StaticAbility::EntersUntapped { under: EntersUnder /* or Actor */, predicate: CardPredicate }` setting `entry.tapped = false` in `apply_replacement` (so CR 616.1 lets the entering controller order `EntersTapped` vs `EntersUntapped`!).
  - Turn ordinal: `PlayerQuantity::TurnsTaken` reading existing `TurnState::own_turn_round(player.0) as i32`.
- **Managym choice:**
  - `Effect::MillCards` proposes `ProposedEvent::Mill { player, count }` per milling player (only `count > 0` matches `ModifyMill`), resolves replacements to final `count`, then runs `mill_objects` on `library_top_objects(player, final_count)` so graveyard replacements (Rest in Peace) still apply to the resulting cards and `CardsThisWay` captures them. `MillUntil` is not a "mill" keyword action (CR 701.13a) and stays unchanged.
  - `Target::ExiledCard(ObjectId)` skips face-down exiled cards (viewer privacy + CR 406.3), checks `state.zones.zone_of(obj) == Some(ZoneType::Exile)` on presence/legality, and respects `exiled_with_source` via `state.exiled_with(source)`.
  - `Starting Town` composes `ReplacementEffect::EntersTappedUnless(EntryUnless::Condition(AllOf([YourTurn, Compare(Player(You, TurnsTaken), Le, 3)])))`.
- **Rust test scenarios:**
  1. Water Crystal: opponent mills 2 -> mills 6; opponent mills 0 -> mills 0; controller mills 2 -> mills 2 (Phase `opponent_mill_replacement_does_not_apply_to_controller`); two Water Crystals -> +8; library with 2 cards milling 1 -> mills all 2 without immediate loss; activation mills hand size (+4 with Crystal active!).
  2. Wind Crystal: life gain 3 -> 6; combined with +1 life gain replacement -> player chooses `(3+1)*2 = 8` vs `3*2+1 = 7`; suppressed when "players can't gain life" is active.
  3. Darkness Crystal: opponent nontoken creature dying -> exiled face up linked to Crystal AND controller gains 2 life immediately (no stack, doubled by Wind Crystal); opponent token dying -> not replaced; own creature dying -> not replaced; competing death replacement (Rest in Peace) -> opponent (affected controller) chooses order; if Darkness Crystal flickers, previously exiled cards are no longer linked (CR 607.2a); activation reanimates chosen linked creature tapped under your control with 2 additional +1/+1 counters (doubled by Earth Crystal!).
  4. Wandering Minstrel: Starting Town on turn 4 or tapped land enters untapped under Minstrel (CR 616.1 choice offered against tapped entry, choosing untapped last leaves it untapped); opponent's tapped land unaffected; Town threshold (5+ Towns) creates 2/2 all-color Elemental; activation pumps other creatures by Town count.
  5. Starting Town: enters untapped on controller's turns 1, 2, 3 (including an extra turn taken as turn 3); enters tapped on turn 4 and when put onto battlefield during an opponent's turn; colorless tap costs 0 life, any-color tap costs 1 life.

### 6. Event-Scoped & Emblem-Covering Trigger Doubling + Static `MustBeBlocked` / `CantActivateAbilities`
- **Cards unlocked:** The Masamune, Stuck in Summoner's Sanctum.
- **Engine precedents & tests:**
  - *Phase:* `crates/engine/src/game/triggers.rs` (`doubler_applies` L18480, `latched_doubler_scope` L18374, `legacy_none_delayed_firing_is_not_doubled` L27834, `every_printed_doubler_scope_is_judged_on_the_latched_path` L27652).
  - *Forge:* `forge-gui/res/cardsfolder/t/the_masamune.txt` (`AddStaticAbility$ Masarmonicon` with `Mode$ Panharmonicon | ValidCard$ Card.Self,Emblem.YouOwn | ValidZone$ Battlefield,Command | ValidCause$ Creature | Origin$ Battlefield | Destination$ Graveyard`), `s/stuck_in_summoners_sanctum.txt` (`S:Mode$ CantBeActivated`).
  - *XMage:* `TheMasamune.java` + `TheMasamuneTest.java::test_OneOrMoreCreaturesDie_TriggersAdditionalTime`, `TeysaKarlovTest.java` (`testTriggers`, `test_OneOrMoreCreaturesDie_TriggersAdditionalTime`, `test_DiesAtSameTimeAsOtherCreatures_TriggersAdditionalTime`).
- **CR rule:** CR 603.2d (additional trigger occurrences scoped to cause & source, including command-zone emblems, excluding delayed triggers), CR 603.10a (look-back when equipped creature dies simultaneously with another creature), CR 613.1f (granted static in Layer 6 can be lost by later ability-loss), CR 602.5 / 605.3 (prohibiting all activated abilities blocks mana abilities too), CR 509.1c (static must-be-blocked requirement).
- **Single owner:** `AdditionalTriggers` & `Restriction` in `managym/state/src/card.rs`; `triggers.rs` (`additional_trigger_times`, `snapshot_lookback_sources`); `effects.rs` (`activations_prohibited`); `block_requirements.rs` (`block_requirements`).
- **Managym choice:**
  - Extend `AdditionalTriggers` with `#[serde(default, skip_serializing_if = "Option::is_none")] pub on: Option<AdditionalTriggerEvent>` (with `AdditionalTriggerEvent::CreatureDies`) and `#[serde(default, skip_serializing_if = "Not::not")] pub include_own_emblems: bool`. Keep existing serde shortcut when both are default so pinned pilots stay untouched!
  - On `TriggerSourceSnapshot`, store `additional_triggers: Option<AdditionalTriggerCounts>` (`{ any: usize, on_creature_dies: usize }`, Copy, zero heap alloc) populated for both `TriggerLocation::Battlefield` and `TriggerLocation::Command` in `snapshot_lookback_sources`, and match `is_creature_dying_event(event)` (both `CardMoved(Battlefield->Graveyard)` of a creature LKI and `DeathBatch` containing a creature LKI — covers both `Dies` and `LeavesTheBattlefield` caused by a creature dying, never `PermanentSacrificed` or delayed triggers).
  - Add `Restriction::CantActivateAbilities` (wired into `Game::activations_prohibited` AND `mana/profile.rs` so the mana solver sees mana-rock lockout!) and `Restriction::MustBeBlocked` (wired into `block_requirements.rs` alongside `Modification::MustBeBlocked`).
- **Rust test scenarios:**
  1. Masamune equipped to a creature with a dies trigger (or Sephiroth): another creature dies -> triggers twice; non-death trigger (e.g., attack trigger on same creature) triggers only once!
  2. Masamune + "Whenever one or more creatures die" batch trigger when 2 creatures die simultaneously -> triggers twice, not thrice (`TheMasamuneTest::test_OneOrMoreCreaturesDie_TriggersAdditionalTime`).
  3. Masamune + Sephiroth emblem (`emblem.sephiroth`): a creature dies -> emblem triggers twice (opponent loses 2, you gain 2); equipped creature itself dies in a board wipe alongside another creature -> BOTH creature's dies trigger AND emblem's dies trigger fire twice via look-back (`TeysaKarlovTest::test_DiesAtSameTimeAsOtherCreatures_TriggersAdditionalTime`).
  4. Masamune attacking bearer has first strike and must be blocked by at least one able blocker; when not attacking (blocking), does not have first strike.
  5. Stuck in Summoner's Sanctum: flash timing; enchants artifact OR creature; taps on entry; prevents untap; prohibits BOTH nonmana activated abilities AND mana abilities (e.g., mana dork / Sol Ring / Starting Town if animated / Treasure)!

### 7. Player Protection from Opponents
- **Cards unlocked:** Absolute Virtue.
- **Engine precedents & tests:**
  - *Phase:* `crates/engine/src/game/replacement.rs` (`ProtectionPlayerScope`, `apply_protection_replacement` L5007).
  - *Forge:* `forge-gui/res/cardsfolder/a/absolute_virtue.txt` (`AddKeyword$ Protection:Player.Opponent:each of your opponents`).
  - *XMage:* `AbsoluteVirtue.java` (`ProtectionFromEachOpponentAbility`), `TrueNameNemesis.java`.
- **CR rule:** CR 702.16k (protection from a player prevents damage from, prevents targeting by, and prevents enchanting by anything controlled by that player — or owned by that player if it has no controller; does not stop untargeted life loss or your own spells/abilities; damage prevention still yields to CR 615.12 "damage can't be prevented").
- **Single owner:** `Modification::ProtectionFromOpponents` in `managym/state/src/effect.rs` + unified `Game::player_protected_from(player, source_controller: Option<PlayerId>)` in `managym/src/flow/effects.rs`, called by `damage.rs`, `resolution.rs` (targeting), `sba.rs` (unattaching opponent Curses), and `proposed_event.rs` (Aura entry onto player).
- **Managym choice:** Keep `Modification::ProtectionFromEverything` unchanged for pinned pilots, add `Modification::ProtectionFromOpponents`, route `Absolute Virtue` through existing `StaticAbility::ControllerHas`, and unify every player-protection consumer through `player_protected_from`.
- **Rust test scenarios:**
  1. Opponent's Lightning Bolt / targeted ability cannot target Absolute Virtue's controller; controller's own Lightning Bolt CAN still target themselves.
  2. Opponent's combat damage and untargeted damage ("deals 2 damage to each player") to controller is prevented; controller's own damage to self is NOT prevented; "damage can't be prevented" lets opponent's untargeted/combat damage through (CR 615.12).
  3. Opponent's Curse Aura cannot target/enchant controller, and an already-attached opponent Curse falls off to graveyard on SBA when Absolute Virtue enters; controller's own Aura on self stays attached.
  4. Untargeted life loss ("each opponent loses 2 life") still reduces controller's life.

### 8. Counter-Bound Continuous Duration, Land-Type Stripping, and Mana-Type-Filtered Triggered Mana Abilities
- **Cards unlocked:** Ultima, Origin of Oblivion.
- **Engine precedents & tests:**
  - *Phase:* No direct Ultima card precedent; uses standard Layer 4 land-type stripping and mana-trigger filtering.
  - *Forge:* `forge-gui/res/cardsfolder/u/ultima_origin_of_oblivion.txt` (`DB$ Effect | ForgetCounter$ BLIGHT | RemoveLandTypes$ True | RemoveAllAbilities$ True | AddAbility$ ColorlessMana`; `T:Mode$ TapsForMana | ValidCard$ Land | Activator$ You | Produced$ C`).
  - *XMage:* `UltimaOriginOfOblivion.java` (`UltimaOriginOfOblivionEffect` discards permanently once `!containsKey(BLIGHT)`, removes basic + nonbasic land types in Layer 4, removes abilities + adds `{T}: Add {C}` in Layer 6; `UltimaOriginOfOblivionTriggeredManaAbility` checks `mEvent.getMana().getColorless() > 0`).
- **CR rule:** CR 611.2a–b (continuous effect from resolving trigger outlives Ultima and permanently ends once the land has no blight counters), CR 305.7 & 205.3i (loses all land types — basic AND nonbasic like Town/Cave/Desert — while keeping Land card type and non-land subtypes like Creature/Forest-dryad subtypes), CR 106.12a ("taps a land for `{C}`" triggers once per resolution that produced >=1 `{C}`, regardless of how many `{C}` it produced).
- **Single owner:** `CounterKind::Blight` in `permanent.rs`, `EffectDuration::WhileAffectedHasCounter(CounterKind)` & `Modification::LoseLandTypes` in `effect.rs` (`layers.rs` Layer 4 + `effects.rs` counter-removal expiry), and `TriggeredManaAbility.produced: Option<Color>` in `card.rs` (`flow/mana.rs` planner + production!).
- **Managym choice:**
  - `EffectDuration::WhileAffectedHasCounter(kind)` is checked immediately upon creation (if placing the counter was prevented, effect ends immediately!) and reaped in `effects.rs` whenever a counter of `kind` is removed leaving 0 on the affected object (permanent expiry per CR 611.2b, matching XMage `discard()` and Forge `ForgetCounter`).
  - `Modification::LoseLandTypes` removes every subtype with `subtype_category(s) == Some(SubtypeCategory::Land)` in Layer 4; Ultima's attack trigger creates three same-timestamp records (`LoseLandTypes`, `LoseAllAbilities`, `GrantActivated({T}: Add {C})`) with `EffectDuration::WhileAffectedHasCounter(CounterKind::Blight)`.
  - `TriggeredManaAbility` adds `#[serde(default, skip_serializing_if = "Option::is_none")] pub produced: Option<Color>`. Both `production_bonuses` (runtime) AND `tap_bonuses` / mana planner in `flow/mana.rs` check `produced.is_none_or(|color| output.color_amount(color) > 0)` so dual-mode lands (Starting Town!) add extra `{C}` ONLY on their `{C}` mode, never on their colored mode.
- **Rust test scenarios:**
  1. Ultima attacks -> puts blight counter on a Forest / Town / utility land -> land loses all land types (no longer Forest/Town) and all printed abilities, gains `{T}: Add {C}`.
  2. Ultima leaves the battlefield -> blighted land stays blighted (CR 611.2a); removing the blight counter immediately restores land types & printed abilities (and putting another blight counter later without a new Ultima trigger does NOT re-enable the ended effect, CR 611.2b).
  3. Tapping a blighted land or Starting Town's `{C}` mode with Ultima produces `{C}{C}` (and mana solver plans with `{C}{C}` available); tapping a Forest for `{G}` or Starting Town's `{W}` mode produces NO extra `{C}`; tapping a `{C}{C}` land triggers once (+1 `{C}`, total `{C}{C}{C}`).

### 9. Coin-Flip Replacement
- **Cards unlocked:** Edgar, King of Figaro.
- **Engine precedents & tests:**
  - *Phase:* `crates/engine/src/game/replacement.rs` (`coin_flip_matcher`/`coin_flip_applier` L5852).
  - *Forge:* `forge-gui/res/cardsfolder/e/edgar_king_of_figaro.txt` (`S:Mode$ FlipCoinMod | CheckSVar$ Count$YouFlipThisTurn | SVarCompare$ EQ0 | Result$ True`).
  - *XMage:* `EdgarKingOfFigaro.java` (`EdgarKingOfFigaroWatcher` tracks `COIN_FLIPPED` per turn even before Edgar enters!) + `EdgarKingOfFigaroTest.java` (`testTraprunnerThenSwindler`, `testSwindlerThenTraprunner`, `testTwoHeadedGiant`).
- **CR rule:** CR 705.1–2, CR 614.1a (replacement effect forces heads/win on first coin-flip batch of the turn; counts flips that occurred earlier in the turn before Edgar entered).
- **Single owner:** `PlayerTurnHistory.flipped_coin: bool` in `managym/src/flow/turn.rs` (append-only column in v11/Scene/text/schema/pyi); `StaticAbility::FirstCoinFlipWins` in `card.rs`; enforced in `Game::flip_coin` (and multi-coin helper `flip_coins`) in `resolution.rs`.
- **Managym choice:** `Game::flip_coin` checks `!self.state.turn.history[player.0].flipped_coin && self.has_functioning_static(Some(player), |_, a| matches!(a, StaticAbility::FirstCoinFlipWins))` -> deterministically returns `true` (without advancing RNG) and sets `flipped_coin = true` on every flip. Always marks `flipped_coin = true` even when Edgar isn't on the battlefield yet, so playing Edgar after an earlier flip that turn does not grant a free win!
- **Rust test scenarios:**
  1. Edgar on board: first flip of the turn deterministically wins (across multiple seeds); second flip of the same turn uses normal RNG; next turn's first flip deterministically wins again (`EdgarKingOfFigaroTest`).
  2. Flipping a coin BEFORE casting Edgar in the same turn consumes the turn's first flip -> next flip after Edgar enters is normal RNG.
  3. Edgar loses all abilities -> first flip of turn uses normal RNG.
  4. Edgar ETB draws cards equal to artifacts controlled (including 0 when none).

### Non-Trivial External Scenarios for Composing Cards (33 Cards)
- **Aettir and Priwen** (`XMage AettirAndPriwenTest`): base P/T updates live in Layer 7b as controller's life total drops from 20 -> 17 -> 14 and persists across turns; Layer 7c pumps/counters apply on top of base P/T.
- **Buster Sword**: combat damage `D` draws first, then offers hand spells with `MV <= D` free (`X = 0` for X-spells, CR 107.3b); declining leaves spell in hand; Buster Sword unattached/destroyed before trigger resolves still uses captured `TriggeringAmount`.
- **Cloud, Planet's Champion**: Equip `{2}` is offered and costs `{0}` when targeting Cloud (even with 0 mana available!), still costs `{2}` when targeting another creature; own-turn-only double strike & indestructible drop on opponent's turn or when unequipped; Dark Knight's Greatsword (`Equip—Pay 3 life`) still pays 3 life when targeting Cloud.
- **Beatrix, Loyal General**: targeting one creature you control, then sequentially choosing 0, 1, or many Equipment to attach; already-attached Equipment preserves timestamp (CR 701.3b); declines cleanly without attaching.
- **Summoner's Grimoire**: Job select Hero + granted attack trigger putting non-enchantment creature onto battlefield untapped/non-attacking vs enchantment creature onto battlefield tapped and attacking (with defender choice); declining leaves card in hand.
- **Ninja's Blades**: granted combat-damage-to-player trigger draws, discards, and makes the *damaged* player (`TriggeringPlayer`) lose life equal to discarded card's mana value (including LKI if discard is exiled by Rest in Peace, and 0 if hand was empty).
- **Astrologian's Planisphere**: granted `AnyOf(casts noncreature, 3rd draw)` trigger tracks draw ordinal per player and puts +1/+1 counter on the *equipped creature* (not Planisphere).
- **The Earth Crystal**: `effects_only: false` doubles +1/+1 counters from both effects and costs; activated ability announces 2-counter distribution among 1 target (2 -> doubled to 4) or 2 targets (1 each -> doubled to 2 each) per CR 601.2d.
- **Magitek Armor & Adventurer's Airship**: full crew contribution choices, including excess crew (tapping creatures beyond minimum power).
- **Paladin's Arms / Dragoon's Lance / Machinist's Arsenal / White Mage's Staff / Sage's Nouliths / Thief's Knife / Black Mage's Rod / Red Mage's Rapier / Samurai's Katana / Dark Knight's Greatsword**: verify granted subtypes, ward, triggered abilities, and Layer-7c bonuses unbind immediately when Equipment moves or falls off; Dark Knight's Greatsword once-each-turn equip limit is per-object.

---

## Implementation Slices (Riskiest Primitive First)

### Slice 1 — Multi-Spec Token Replacement & Job Select + Composing Job Select Equipment (17 cards)
- **Primitives & unifications:**
  - `ProposedEvent::CreateTokens` unified to `SmallVec<[(TokenSource, i32); 1]>` in `managym/src/flow/proposed_event.rs`.
  - `ReplacementEffect::AddTokens { token: String, count: i32 }` in `managym/state/src/card.rs`, `functioning_abilities.rs`, `proposed_event.rs`, `record_vocabulary.rs`, `observability.rs`.
  - Add `token.frog` in `managym/cards/src/tokens.rs`.
  - Shared `job_select()` helper in `managym/cards/src/fin.rs` using `CreateToken("token.hero", 1)` + `SelectCards(CanEquip { equipment: This, hosts: CreatedThisWay }, min: 1, max: 1, [Attach(Selected)])`.
  - Mark all 4 `job-select` rulings `tested` in `managym/tests/fixtures/mechanic_rulings.jsonl`.
- **Cards (17):** Quina, Qu Gourmet + all 16 Job Select Equipment (Monk's Fist, Warrior's Sword, Bard's Bow, Dragoon's Lance, Paladin's Arms, Machinist's Arsenal, Samurai's Katana, White Mage's Staff, Sage's Nouliths, Thief's Knife, Black Mage's Rod, Red Mage's Rapier, Dark Knight's Greatsword, Astrologian's Planisphere, Ninja's Blades, Summoner's Grimoire).
- **Test roots & filters:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test fin --test catalog --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings`

### Slice 2 — Damage Redirection, Persistent Marked Damage, and Duration-Bounded Damage Doubling (2 cards)
- **Primitives:**
  - `DamageTransform::RedirectToSource`, `StaticAbility::KeepMarkedDamage` in `card.rs`; wired in `proposed_event.rs`, `damage.rs`, `functioning_abilities.rs`.
  - `Modification::DoubleDamageReceived` in `effect.rs` + `ObjectSelector::TriggeringPlayer` in `ability.rs`; wired in `resolution.rs`, `proposed_event.rs`, `effects.rs`, `agent/`, `scene/`, `text_observation.py`.
- **Cards (2):** Ancient Adamantoise, Lightning, Army of One.
- **Test roots & filters:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test fin --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib damage`

### Slice 3 — Control-Change Triggers, `Effect::Unattach`, `Effect::Attach` Unification, and Departed-Host LKI (5 cards)
- **Primitives & unifications:**
  - `GameEvent::ControlChanged { object, permanent, from, to }` from `commit_control_change` in `zones.rs`; `TriggerCondition::ControlChanged` & `TriggerSubject::Remembered` in `ability.rs` / `triggers.rs`.
  - `Effect::Unattach { what }` + `Condition::AttachedTo { attachment, host }` in `ability.rs` / `resolution.rs`.
  - Unify `Effect::Attach` `attachment.is_this()` to set `frame.moved` when `attach_permanent_to` succeeds.
  - `ObjectLki.attachments: Box<[ObjectId]>` in `game_object.rs` / `zones.rs` + `ObjectSelector::AttachedTo` LKI fallback in `resolution.rs`.
- **Cards (5):** Stolen Uniform, Zidane, Tantalus Thief, Unexpected Request, Magitek Scythe, Zack Fair.
- **Test roots & filters:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test fin --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib triggers`

### Slice 4 — Replacement Suite: Mill, Life-Gain Multiplier, Linked Death-Exile + Exile Targeting, Enters Untapped, Turn Ordinal (5 cards)
- **Primitives & unifications:**
  - `ProposedEvent::Mill` + `ReplacementEffect::ModifyMill { who, multiplier, additional }` in `proposed_event.rs` / `resolution.rs` / `card.rs`.
  - Unify `ReplacementEffect::ModifyLifeGain` with `multiplier: i32` (default 1).
  - Extend `ReplacementEffect::ExileIfWouldDie` with `linked: bool` + `gain_life: i32`; add `Target::ExiledCard(ObjectId)` in `game_object.rs` + `TargetSpec.exiled_with_source: bool` across `targeting.rs`, `resolution.rs`, `interchangeable.rs`, `continuation.rs`, `presentation_lines.rs`.
  - Add `ReplacementEffect::EntersUntapped` + `StaticAbility::EntersUntapped` in `card.rs` / `proposed_event.rs`; add `token.all_colors_elemental` in `tokens.rs`.
  - Add `PlayerQuantity::TurnsTaken` in `ability.rs` / `resolution.rs` reading `TurnState::own_turn_round`.
- **Cards (5):** The Water Crystal, The Wind Crystal, The Darkness Crystal, The Wandering Minstrel, Starting Town.
- **Test roots & filters:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test fin --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib proposed_event`

### Slice 5 — Event-Scoped & Emblem Trigger Doubling, Unified Restrictions, Player Protection, Counter-Bound Land Blight, and Coin-Flip Replacement (5 cards)
- **Primitives & unifications:**
  - `AdditionalTriggers` gains `on: Option<AdditionalTriggerEvent>` (`CreatureDies`) and `include_own_emblems: bool`; `TriggerSourceSnapshot` carries `AdditionalTriggerCounts` across battlefield and command-zone look-back snapshots.
  - Unify `activations_prohibited` and `block_requirements` to read `Restriction::CantActivateAbilities` (also in `mana/profile.rs`) and `Restriction::MustBeBlocked`.
  - Unify player protection behind `Game::player_protected_from` adding `Modification::ProtectionFromOpponents`.
  - Add `CounterKind::Blight`, `EffectDuration::WhileAffectedHasCounter(CounterKind)`, `Modification::LoseLandTypes`, and `TriggeredManaAbility.produced: Option<Color>` (in both runtime `production_bonuses` and mana planner `tap_bonuses`).
  - Add `PlayerTurnHistory.flipped_coin: bool` + `StaticAbility::FirstCoinFlipWins` (append-only v11/Scene/text/schema/pyi).
- **Cards (5):** The Masamune, Stuck in Summoner's Sanctum, Absolute Virtue, Ultima, Origin of Oblivion, Edgar, King of Figaro.
- **Test roots & filters:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test fin --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib layers`

### Slice 6 — Remaining Composing Cards, Fixtures, Printings & Card-Batch Handoff Checks (17 cards)
- **Cards (17):** Magitek Armor, Adventurer's Airship, Phantom Train, Tonberry, Item Shopkeep, Evil Reawakened, Diamond Weapon, The Earth Crystal, Lion Heart, Coral Sword, Ultima Weapon, Sleep Magic, Aettir and Priwen, Excalibur II, Buster Sword, Cloud, Planet's Champion, Beatrix, Loyal General.
- **Catalog, fixtures & receipts:**
  - Append Scryfall entries for all 51 cards to `managym/tests/fixtures/scryfall_cards.json` (text append, never JSON re-dump).
  - Update `managym/cards/src/reprints.tsv` / `boosters.tsv` if needed, remove all 51 planning rows from `.lf/wave/coverage/review.jsonl`.
  - Rebuild & atomically install the Python native extension (`managym/AGENTS.md#rust-commands-and-bindings`).
  - Refresh Academy fixtures (`uv run --extra dev python scripts/refresh_academy_fixtures.py`) and conformance receipts (`./scripts/record-conformance`), update `protocol/experience-v1.schema.json`, `managym/__init__.pyi`, `tests/public_api.json` (`scripts/public_api.py record` for additive `PlayerTurnHistory.flipped_coin`).
- **Final Slice Handoff Checks (`docs/development.md#card-batch-handoff-checks`):**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test conformance_tests)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test catalog scryfall::)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings -- --nocapture)` (verify `fin / job-select`: `4 / 4 / 0 / 0 / 0`)
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib state_edit)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)')`
  - `uv run --no-project python scripts/card_tests.py`
  - `uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q`
  - `uv run --extra dev pytest tests/model/test_input_scales.py tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py tests/env/test_named_observation_layout.py tests/test_public_api_contract.py -q`
  - `uv run python scripts/public_api.py check`
  - `uv run python scripts/cards/coverage.py report --set fin` (confirm 0 missing in `attachments`/`replacements` and 0 `admitted_untested` for FIN 4)

---

## Stress Shapes (for `card-perf`)

Add `managym/examples/bench_states/fin_equipment.rs` measuring sizes 4 / 8 / 16:

| Shape | Cards | Step | Growth axis |
|---|---|---|---|
| `beatrix-equipment-attach` | Beatrix, Loyal General + `N` Equipment + `N` creatures | Beginning of Combat | Sequential `SelectCards` + `CanEquip` without exponential subset expansion |
| `quina-doubled-tokens` | Quina, Qu Gourmet + Anointed Procession + `N` Job Select entries | Main (ETB resolution) | Replacement ordering + `SmallVec` multi-token batch + Job select attachment choice |
| `masamune-emblem-deaths` | Equipped creature with The Masamune + `N` Sephiroth emblems + `N` dying creatures | Main (simultaneous wipe) | Look-back `AdditionalTriggerCounts` scan across battlefield + command-zone emblems |
| `adamantoise-damage-redirect` | Ancient Adamantoise + `N` attackers + `N` friendly permanents | Combat Damage | Damage redirection replacement pipeline + re-evaluation per damage event |
| `ultima-blight-lands` | Ultima, Origin of Oblivion + `N` Starting Towns & blighted lands | Main (mana planning) / Combat | `TriggeredManaAbility.produced` mana solver + `WhileAffectedHasCounter` layer evaluation |
| `zack-fair-equipment-lki` | Zack Fair equipped with `N` Equipment + `N` friendly creatures | Main (activation resolution) | `ObjectLki.attachments` capture & `CanEquip` LKI selection |
| `cloud-equip-discount` | Cloud, Planet's Champion + `N` Equipment + `N` other creatures | Main (priority offers) | Target-dependent Equip cost reduction (`CostTarget::This`) offer scan |
| `magitek-crew-choices` | Magitek Armor + `N` varied-power creatures | Main (crew payment) | Sequential excess-crew payment choices without subset blowup |
| `darkness-crystal-exile` | The Darkness Crystal + `N` exiled opponent creatures | Main (activation targeting) | `Target::ExiledCard` + `exiled_with_source` candidate scan |
| `machinist-arsenal-artifacts` | Machinist's Arsenal equipped to Hero + `N` artifacts | Main / Combat | Dynamic Layer-7c P/T recomputation & layer cache invalidation |

## Pass log
- Pass 1 (Slice 1 start): `job_select()` + `job_equipment(Job{..})` helper and Monk's Fist, Warrior's Sword, Bard's Bow in fin.rs; test `job_select_equipment_makes_and_equips_a_hero`. Finding: `ObjectSelector::CanEquip` yields *equipment*, not hosts, so job select is `select_cards(CreatedThisWay, creature, 1, 1, [attach(Selected)])` (no CanEquip). Next: 13 remaining Job Select equipment via `Job` (some need extra abilities), then multi-spec `CreateTokens` + `AddTokens` + Quina + `token.frog`, then rulings 2–4 in mechanic_rulings.jsonl. Catalog/scryfall/review.jsonl rows deferred to final slice.
- Pass 2: `Job` builder (`Job::new(..).pump().keywords().trigger().grant_static().equip()`, `during_your_turn`) plus 11 more Job Select Equipment (Dragoon's Lance, Paladin's Arms, Machinist's Arsenal, Samurai's Katana, White Mage's Staff, Sage's Nouliths, Thief's Knife, Black Mage's Rod, Red Mage's Rapier, Dark Knight's Greatsword, Astrologian's Planisphere); table test covers stats/job/keywords for all 14. Granted triggers/ward/once-per-turn life equip are built but not behaviorally tested yet. Remaining: Ninja's Blades (discard MV life loss; id a6b5af82-3646-44f9-ac12-1d7fa698f037, no reminder text) and Summoner's Grimoire (hand->battlefield, enchantment enters tapped+attacking; id d9fda3fc-569d-49f8-a2ed-e0b1d6668426; type Book Equipment, Shaman). Then multi-spec CreateTokens + AddTokens + token.frog + Quina, rulings in mechanic_rulings.jsonl, behavioral tests for granted triggers. Scryfall oracle text fetchable: `curl api.scryfall.com` (python urllib fails SSL).
- Pass 3: Ninja's Blades + Summoner's Grimoire (Job `.subtypes(&["Book","Equipment"])`), all 16 Job Select Equipment built; table test extended. Untested in play: Blades loot/MV life loss, Grimoire enchantment-enters-tapped-and-attacking (If on Selected.matching(enchantment) -> Move attacking). Next: multi-spec CreateTokens + AddTokens + token.frog + Quina; job-select rulings; behavioral tests for granted triggers/ward/Greatsword equip.

- Pass 4: `ProposedEvent::CreateTokens.added: Vec<(TokenSource, i32)>` (not the planned SmallVec specs rewrite: smaller churn, same semantics; MultiplyTokens multiplies added too), `ReplacementEffect::AddTokens`, `token.frog`, Quina, 2 tests (Job select choice among Hero+Frog; 3-Hero creation → 1 Frog). Not done: Quina+Anointed Procession ordering test, tapped/delayed-sac creators, activated sac-Frog test. Next: job-select rulings in mechanic_rulings.jsonl, behavioral tests for granted triggers/Paladin ward/Greatsword/Planisphere/Machinist/Blades/Grimoire; then the remaining ~34 non-Job attachments/replacements cards (see Card Classification).
- Pass 5: tests for job-select rulings 2–4 (Hero death leaves Equipment, re-equip, Anointed Procession doubled Heroes equip one); marked tested in mechanic_rulings.jsonl. Ruling 1 (entry triggers see unmodified 1/1 Hero) still `needs` — add an entry-trigger test (e.g. a creature-enters trigger). Behavioral tests for Paladin ward, Greatsword, Planisphere, Machinist, Blades, Grimoire, Quina+Procession ordering NOT done. Next: those tests, ruling 1, then remaining ~34 non-Job attachments/replacements cards.
- Pass 6: tests for Machinist scaling, Greatsword life-equip once per turn, Planisphere noncreature-cast counter (all pass). Still untested: Paladin ward, Blades loot, Grimoire enchantment-attacking, Planisphere third-draw, ruling 1, Quina+Procession order, sac-Frog. Next: those, then the ~34 non-Job cards.
- Pass 7: Paladin's Arms ward test (declined ward keeps Hero; paid ward lets Strike kill it), passes. Still untested: Blades loot, Grimoire enchantment-attacking, Planisphere third-draw, ruling 1, Quina+Procession order, sac-Frog. Next: those, then ~34 non-Job cards (Lion Heart, Coral Sword, Ultima Weapon, Aettir and Priwen, Excalibur II, Buster Sword, Cloud, Beatrix first); final slice not started.
- Pass 8: non-Job Equipment Lion Heart, Coral Sword, Ultima Weapon (shared `equipment()`/`attached_pump()` helpers in fin.rs) with 3 passing tests. Targeted entry triggers need `support::play::enter_until_target`. Next: Aettir and Priwen, Excalibur II, Buster Sword, Cloud, Planet's Champion, Beatrix, Loyal General; then remaining ~28 cards; untested Job items from pass 7 list; final slice.
- Pass 9: Aettir and Priwen, Excalibur II, Buster Sword, Cloud, Beatrix defined in fin.rs (registered); tests pass for Aettir (live base P/T), Excalibur II (charge counters via Hinterland Sanctifier), Cloud (equip discount only when targeting Cloud, double strike/indestructible via `CardPredicate{equipped:true}` + YourTurn). UNTESTED: Buster Sword trigger (MayCast Below(TriggeringAmount+1), free, from hand), Beatrix (SelectCards over each_you_control(Equipment), may, attach to Target; need a test driver for SelectCards choices — find how job-select tests answer SelectCards). Planet's Champion/Loyal General done = Cloud/Beatrix. Next: test Buster Sword + Beatrix, then Planet's remaining ~28 attachment/replacement cards; Job untested list; final slice. Committed.
- Pass 10: Buster Sword + Beatrix tested (SelectCard via offered_cards/select_card; Decline ends multi-pick; MayCast offers SelectCard after trigger resolves with 2 passes). Committed. Next: remaining ~28 attachment/replacement cards (Ancient Adamantoise, Lightning Army of One, Stolen Uniform, Zidane, Unexpected Request, Magitek Scythe, Zack Fair, The Masamune, Stuck in Summoner's Sanctum, The Darkness Crystal, ...), Job untested list, final slice.
- Pass 11: Evil Reawakened, Sleep Magic, Tonberry, Item Shopkeep, Diamond Weapon, Phantom Train built+tested (commit below). Note: can_cast is stale after direct state injection; cast for real. Next: Magitek Armor, Adventurer's Airship, The Earth Crystal (composing); then engine-mechanism cards (Adamantoise, Lightning, Stolen Uniform, Zidane, Tantalus, Unexpected Request, Magitek Scythe, Zack, Masamune, Sanctum, 4 Crystals, Minstrel, Starting Town, Absolute Virtue, Ultima, Edgar); Job untested list; final slice.
- Pass 12: Magitek Armor (Crew 1 + Hero ETB), Adventurer's Airship, The Earth Crystal built+tested (Earth Crystal cost reduction untested; doubling tested via activation). Next: engine-mechanism cards (Adamantoise, Lightning, Stolen Uniform, Zidane, Tantalus, Unexpected Request, Magitek Scythe, Zack, Masamune, Sanctum, other 3 Crystals, Minstrel, Starting Town, Absolute Virtue, Ultima, Edgar); Job untested list; final slice.
- Pass 13: `ReplacementEffect::ModifyLifeGain` gained `multiplier` (skipped on serialize when 1); The Wind Crystal built+tested (doubling via lifelink, team flying/lifelink; white cost reduction untested). Full `fin` suite 267 pass. NOTE: none of the other 17 engine-mechanism cards' primitives exist yet (grep confirms: no RedirectToSource, Unattach, ControlChanged trigger, ModifyMill, EntersUntapped, TurnsTaken, ProtectionFromOpponents, FirstCoinFlipWins, Mill proposed event, emblem trigger doubling). Fetch card text via `curl -G api.scryfall.com/cards/named --data-urlencode exact=<name>`. Next: Slice 4 rest (Water Crystal/ProposedEvent::Mill, Minstrel EntersUntapped, Starting Town TurnsTaken, Darkness Crystal), then Slice 3, 2, 5; Job-item tests; final slice.
- Pass 14: `ReplacementEffect::ModifyMill` (applied via `Game::modified_mill_count` in `Effect::MillCards`, no `ProposedEvent::Mill` — all matching mods compose multiply-then-add, no 616.1 ordering; simpler than plan), `StaticAbility::EntersUntapped{predicate}` (your matching permanents drop EntersTapped candidates), `PlayerQuantity::TurnsTaken`, `token.all_colors_elemental`. Built+tested: The Water Crystal, The Wandering Minstrel (untapped lands, 5-Town ballad), Starting Town. `fin` suite 271 pass; record_vocabulary/value_tests pass. Not tested: Minstrel pump activation. Remaining Slice 4: Darkness Crystal (needs ExileIfWouldDie linked+gain_life, Target::ExiledCard / exiled_with_source). Then Slices 3, 2, 5; Job-item tests; final slice.
- Pass 15: `ExileIfWouldDie` gained `linked` + `gain_life` (PendingEvent.exile_link; link pushed and life gained via change_life when the exile commits). The Darkness Crystal built+tested (exile+2 life, own creature dies, reanimate tapped +2 counters; non-targeting SelectCards, see questions.md). Fixed observability witness for `StaticAbility::EntersUntapped`. fin/hob/fra/observability suites pass. Slice 4 done except untested: Crystal vs token/competing replacement, Minstrel pump. Next: Slices 3, 2, 5; Job-item tests; Diamond Weapon/Item Shopkeep/Wind Crystal tests; final slice.
- Pass 19: Slice 3 DONE and committed: ControlChanged event/trigger, TriggerSubject::Remembered (delayed watcher filters), Effect::Unattach, Condition::AttachedTo{attachment,host:Whose,predicate}, Attach sets Moved for source, ObjectLki.attachments (Vec), AttachedTo(This) departed-source fallback, end_turn_modifiers drains pending events before expiring ThisTurn watchers; Stolen Uniform, Zidane, Unexpected Request, Magitek Scythe, Zack Fair + tests (fin+observability green). Stolen Uniform's intervening-if is an in-program Effect::If (resolution check), not a trigger-time intervening-if. Next: Slice 2, Slice 5, untested Job/Diamond Weapon/Item Shopkeep/Wind/Darkness Crystal/Minstrel cases, final slice (fixtures, 51 review.jsonl rows, handoff checks).
- Pass 20: Slice 2 DONE (commit "Add DamageTransform::RedirectToSource..."): `DamageTransform::RedirectToSource` (non-preventing; applies only while the replacement source is a live permanent; `damage_transform_applies` now takes the source), `StaticAbility::KeepMarkedDamage` (read in `Game::clear_damage` via `for_each_functioning_static`), `Modification::DoubleDamageReceived` (player record, candidate built in `damage_replacement_candidates` before the Object-only early return; one doubling per record), `ObjectSelector::TriggeringPlayer` (resolve_affected). Ancient Adamantoise and Lightning, Army of One + 5 tests; observability witnesses added; `fin`+`observability` (284+106) and full `cargo test -p managym-engine --lib` (848) pass, so the `end_turn_modifiers` change is clean. Test tips: `five_color_setup` gives no lands for a player whose copies were force-placed — use `force_lands(&mut s, 0, "Mountain", 2)` and `force_new_card_in_hand` BEFORE advancing steps; scryfall needs `https://`. Next: Slice 5 (Masamune, Stuck in Summoner's Sanctum, Absolute Virtue, Ultima Origin of Oblivion, Edgar King of Figaro — fetch Oracle text first), then untested Job/Diamond Weapon/Item Shopkeep/Wind/Darkness Crystal/Minstrel cases, then final slice (fixtures, review.jsonl rows, handoff checks).
- Pass 21: Slice 5 partial, two commits. (a) `Restriction::CantActivateAbilities`/`MustBeBlocked` (read by `activations_prohibited`, which mana.rs already consults, and `block_requirements`) + Stuck in Summoner's Sanctum + test. (b) `Modification::ProtectionFromOpponents` (appended last in `MODIFICATION_NAMES`, now 56) behind `Game::player_protected_from(player, Option<controller>)` used by damage, targeting, can_enchant_player + Absolute Virtue + Curse-targeting test (damage path untested). fin+observability (286+106) and engine lib (848) green. Masamune first-strike/must-be-blocked is `StaticContinuous{Attached, cond AttachedMatches(attacking)}` + `Restriction::MustBeBlocked{unless: Not(AttachedMatches(attacking))}`. Remaining: Masamune (AdditionalTriggers `on`/`include_own_emblems` + snapshot counts), Ultima (Blight, WhileAffectedHasCounter, LoseLandTypes, TriggeredManaAbility.produced), Edgar (flipped_coin column across 7 surfaces: turn.rs, observation_layout/encoder, experience.py, experience_projection.py, __init__.pyi, text_observation.py, schema json, ui types.ts, public_api.json; FirstCoinFlipWins in `flip_coin` resolution.rs:1731), then untested Job/Diamond Weapon/Item Shopkeep/Wind/Darkness Crystal/Minstrel cases, then final slice.
- Pass 22: Edgar DONE: `PlayerTurnHistory.flipped_coin` (turn_state col 33, width ABI 34, archive loader truncates for older writers), `StaticAbility::FirstCoinFlipWins` in `Game::flip_coin`; surfaced in layout/encoder/experience.py/projection/pyi/text_observation/schema/types.ts/public_api.json; fin+observability (287+106) green. Python tests deferred (no pytest in worktree venv; needs rebuilt extension). Edgar ETB draw untested. Remaining: Ultima (Blight, WhileAffectedHasCounter, LoseLandTypes, TriggeredManaAbility.produced), Masamune, untested Job/Diamond Weapon/Item Shopkeep/Wind/Darkness Crystal/Minstrel, final slice.
- Pass 23: Ultima DONE: `CounterKind::Blight` (ALL=38), `EffectDuration::WhileAffectedHasCounter(kind)` (observation duration code 8, layout size 8; `record_continuous` drops affected objects lacking the counter; `TrackedState::change_counters` is now `pub` and ends matching records when the count reaches 0; test helper `set_counters` routes through it), `Modification::LoseLandTypes` (Layer 4, MODIFICATION_NAMES 57), and `TriggeredManaOutput::FixedIfProduced{produced,mana}` (deviation from plan: filter lives on the output, so planner and runtime share it with no extra plumbing). 2 tests; fin+observability (289+106) and engine lib (848) green. Remaining: Masamune (AdditionalTriggers `on`/`include_own_emblems` + snapshot counts; first strike/must-be-blocked per Pass 21 note), untested Job/Diamond Weapon/Item Shopkeep/Wind/Darkness Crystal/Minstrel/Edgar-draw cases, final slice (fixtures, 51 review.jsonl rows, handoff checks, Python tests after extension rebuild).
- Pass 24: Masamune DONE: `AdditionalTriggers{on: Option<AdditionalTriggerEvent::CreatureDies>, include_own_emblems}` (serde unchanged for default shape), `AdditionalTriggerCounts{any,on_creature_dies}` on `TriggerSourceSnapshot` (emblem sources counted via Command zone), `is_creature_dying_event` (CardMoved/DeathBatch). Masamune uses Attached statics (grantor = Masamune, so "emblem you own" is the Masamune controller's — differs only if control of the bearer changes). 2 tests (equipped dies trigger x2, emblem x2); fin 291, observability 106, engine lib 848 green. Combat first strike/must-be-blocked untested. Remaining: Job/Diamond Weapon/Item Shopkeep/Wind/Darkness Crystal/Minstrel/Edgar-draw tests, Masamune combat test, final slice (fixtures, 51 review.jsonl rows, handoff checks, extension rebuild + Python tests).
- Pass 26: Edgar draw test; review.jsonl rows (51) removed; scryfall fixture +51 entries (curl); Quina text fixed; handoff Rust checks (conformance, catalog scryfall, mechanic_rulings, state_edit) green; extension rebuilt, fixtures refreshed, text_observation + public_api_contract (148) green. Deferred: refresh_printings.py (needs bulk file), record-conformance receipts, input_scales/label pytest.

- Review-fix pass 1 (commit below): done review targets 2 (Blades CardsThisWay), 3 (Starting Town YourTurn), 8 (Coral Sword TargetClause), 11-cleanup (summon_anima assertion, coliseum pass_priority, cargo fmt); fin 293 green. Directed tests for these NOT yet added. Remaining: 1,4,5,6,7,9,10,11(python/receipts/boosters),12.

---

## Review targets

**Decision Pass 3 (`advance`, commit `1869aa9b20`):** None — all Decision Pass 2 targets are closed and verified after syncing `main` (`55c0484b8f`):

- **Zero-coverage live-branch tests (`820c2bcaba..0c05d0e05f`):** 9 commits added `summoners_grimoire_puts_an_enchantment_creature_in_tapped_and_attacking`, `absolute_virtue_knocks_an_opponents_curse_off_its_controller`, `diamond_weapon_takes_no_combat_damage`, `masamune_doubles_dies_triggers_when_a_wipe_kills_the_bearer_too`, `masamune_doubling_stops_when_the_bearer_loses_all_abilities`, `zack_fair_moves_only_the_chosen_equipment`, `quina_frog_enters_tapped_when_the_creation_makes_tokens_tapped` (with the CR 614.6 note corrected in `.lf/scratch/questions.md`), `adamantoise_keeps_redirected_damage_through_cleanup`, and `token_replacement_matches_added_tokens_and_keeps_a_non_matching_primary` in `managym/src/flow/proposed_event.rs`. No production concepts changed since Decision Pass 2, so `.lf/scratch/concept-review.page.html` is unchanged.
- **Native extension & cross-consumer checks (all green on `1869aa9b20`):** `managym/_managym.cpython-313-darwin.so` rebuilt post-merge (`2026-12-06 03:42:46`); `cargo fmt --all -- --check` clean; `fin` 323/323, `proposed_event::` 16/16, `conformance_tests` 3/3, `semantic_conformance_tests` 23/23, `rules_tests mechanic_rulings` 2/2 (`fin job-select` 4/4/0/0/0), `catalog scryfall::` 12/12, `observability` 108/108; Python cross-consumer pytest 224/224 (`test_text_observation`, `test_input_scales`, `test_effect_vocabulary`, `test_admission`, `test_pinned_pilot`, `test_named_observation_layout`, `test_observation_batch_archive`, `test_public_api_contract`); `public_api.py check` clean; `card_tests.py` clean; `coverage.py report --set fin` 0 missing/untested for FIN 4; 0 FIN 4 rows remaining in `.lf/wave/coverage/review.jsonl`.

## Deferred findings

- **Test-polish follow-ups from Decision Pass 3 (`compress` / `ship-review`):**
  - `adamantoise_keeps_redirected_damage_through_cleanup` (`managym/cards/tests/cards/fin.rs:10683`) duplicates the cleanup assertion in `adamantoise_takes_damage_for_its_controller_and_keeps_it_through_cleanup`; replace or tighten it with `Modification::DamageCantBePrevented` to directly exercise CR 615.12 (`DamageTransform::RedirectToSource::prevents() == false`).
  - `masamune_doubling_stops_when_the_bearer_loses_all_abilities` (`managym/cards/tests/cards/fin.rs:10540`) applies `Modification::LoseAllAbilities` to `masamune` (matching its doc comment) rather than `sephiroth` (matching its function name); align the name or also assert bearer ability loss.
  - `Absolute Virtue`: targeting, SBA Curse falloff, and self-damage are tested; optionally add a dedicated opponent-Bolt-prevented + CR 615.12 override assertion (`damage.rs:70`).

- **Secondary/duplicate card test scenarios moved out of blocking targets:** Lightning double Stagger (4x) & mid-combat lifelink, Stuck in Summoner's Sanctum artifact enchant & mana-activation rejection, The Wind Crystal CR 616.1 order with additive life gain, The Masamune non-death trigger firing once, Summoner's Grimoire decline, Zack Fair departed-Equipment filter, and two distinguishable Adamantoises CR 616.1 order choice.
- **Player protection in `damage.rs::damage_is_prevented` (pre-existing mechanism):** Player protection (`ProtectionFromEverything` / `ProtectionFromOpponents`) runs in `commit_damage` instead of as a CR 616.1 prevention candidate in `damage_replacements` (unlike creature protection at `proposed_event.rs:3105`), so a player controlling both Absolute Virtue and Ancient Adamantoise cannot choose to prevent instead of redirect. Pre-existing design; track separately if needed.
- **`triggers.rs:1954` scope guard, `interchangeable.rs:3082`, & `ability_description.rs:1622`:** Safe today (Masamune uses Layer 6 `GrantStatic` with `StaticScope::This`; `Target::ExiledCard(_) => None` is conservative; only `exiled_with_source` targets exile). Optional hardening in `compress` or a follow-up.
- **The Water Crystal (`ProposedEvent::Mill`):** Currently only legendary Water Crystal (`+4`) carries `ModifyMill`, so no CR 616.1 ordering conflict is observable in the catalog. Route `Effect::MillCards` through `ProposedEvent::Mill` when a second mill replacement (e.g., Bruvac) lands, or drop the unused `multiplier` field during `compress`.
- **`Effect::Attach.optional` dead field:** `managym/src/flow/resolution.rs:3818` ignores `optional`, causing `magitek_scythe` to wrap `Attach` in `SelectCards(from: This)`. Clean up in `compress` or a separate Task.
- **Beatrix `SelectCards.max`:** replace `EffectValue::Fixed(100)` with `ObjectSelector::each_you_control(equipment).count()` in `compress`.
- **Low-value duplicate tests moved out of blocking targets:** individual granted-trigger tests for White Mage's Staff / Sage's Nouliths / Thief's Knife / Black Mage's Rod / Red Mage's Rapier, Planisphere 3rd-draw trigger, Starting Town colored tap mode, and non-`Whenever` delayed-trigger `intervening_if` arms.
- **Multi-coin simultaneous flips for Edgar:** `Game::flip_coin` flips one coin at a time; add a `flip_coins(player, n)` helper once a multi-coin catalog card lands.
- **Checks deferred to CI / local cache:** `scripts/judge_qa_census.py check` (incomplete local `.cache/judge_qa/cranial_insertion/archive_2021.html`), `academy/ui` `npm run check` (`node_modules` unpopulated in this worktree).
- **Stress shapes (`managym/examples/bench_states/fin_equipment.rs`):** owned by the downstream `card-perf` step.
- Pass 27: test_input_scales width 41->42 fixed (14 pass), committed. Next: engine items 5,6,7,1,4,9; then 10, rest of 11, 12.
- Pass 28: only added `water_crystal_with_an_empty_hand_mills_nothing` (item 9 test half; Crystal is legendary so the two-Crystal +8 case is impossible, drop it). Engine items 5,6,7,1,4,9-route and Starting Town opponent-turn test (force_permanent bypasses replacements; needs real play_land on opponent turn) still open, plus 10, rest of 11, 12.
- Pass 29: added `ninjas_blades_loses_life_equal_to_the_discarded_mana_value` (Hill Giant is MV 4; hand cleared first, select_card on the discard). Committed. Engine items 5,6,7,1,4,9-route still open (not started: each is a multi-file engine change); then 10, rest of 11, 12, Coral Sword/Starting Town directed tests.
- Pass 30: Darkness Crystal + Wind Crystal doubling test added and committed. Decided NOT to add `Target::ExiledCard` (touches ~25 sites across targeting/observation/continuation/decision surfaces for a card whose only difference is choosing on resolution; see questions.md). Still no tests for token/Rest in Peace/flicker unlink (no token helper found). Next: item 6 Quina CreateTokens replacement + Anointed Procession ordering, item 7, item 4, item 9, Coral Sword/Starting Town tests, then items 10-12.
- Pass 32: item 6 done: pending CreateTokens projects added tokens (effect_execution.rs); Quina+Procession CR 616.1 order test (6H+1F vs 6H+2F). Engine already offered both orders. Opponent/tapped/sac-Frog tests and Modification::MultiplyTokens move still open. Next: item 7 (delayed-trigger intervening_if), 4, 9.
- Pass 33: item 7 done (9cd7c899b2): Effect::CreateDelayedTrigger.intervening_if checked at trigger time (DelayedEffects::with_intervening_if, EffectFrame::for_delayed_check) and at resolution; Stolen Uniform uses it; both uniform tests green; description text shows the condition. Next: items 4, 9, Coral Sword/Starting Town opponent-turn tests, 10-12, then open item 6 tests.
- Pass 35: item 4 done: `ReplacementEffect::EntersUntapped` candidate from `StaticAbility::EntersUntapped` (retain hack removed); tests for effect-tapped entry override and CR 616.1 order with Starting Town. Item 9 skipped (questions.md). fin 298, observability 108, engine lib 857 green. Next: Coral Sword + Starting Town opponent-turn tests, items 10-12, open item 6 tests (opponent tokens, tapped Frog, sac-Frog, MultiplyTokens move), Stolen Uniform no-window test.

## Pass 36
- Coral Sword leaving before ETB resolves test committed (item 8). Starting Town opponent-turn test still needs a player-1 `play_land` helper. Next: item 10 Python text observation (needs rebuilt extension), items 11-12, item 6 tests.

## Pass 37
- Starting Town opponent-turn test + `play_land_as` helper committed. Remaining: item 10 Python text observation (needs rebuilt extension), items 11-12, item 6 tests, Stolen Uniform no-cleanup-window test.
- Pass 38: item 10 formatting added (text_observation.py phrases + duration, Academy badges.ts/inspect.ts) for ProtectionFromOpponents, DoubleDamageReceived, LoseLandTypes, WhileAffectedHasCounter. Python tests in tests/semantic/test_text_observation.py NOT written (need rebuilt extension). Next: those tests after extension rebuild, items 11-12, item 6 tests, Stolen Uniform no-cleanup-window test.

- Pass 39: fixed counter-bound duration rendering (engine string is `WhileAffectedHasCounter(<Kind>)`, now prefix-matched); added record-level text test for ProtectionFromOpponents/DoubleDamageReceived/LoseLandTypes. Next: items 11-12 (fixture refresh, handoff checks, `job-select` ruling 1 test), item 6 tests, Stolen Uniform no-window test.
- Pass 40: job-select ruling 1 test added (Welcoming Vampire sees unmodified Hero) and ledger row marked tested. Next: refresh_academy_fixtures + handoff checks (final slice), item 6 tests (opponent tokens, tapped Frog, sac-a-Frog, MultiplyTokens move), Stolen Uniform no-window test.

- Pass 45 (final slice, handoff checks done, all committed): extension rebuilt+installed; archive tests fixed (`flipped_coin`); choice-navigation fixture refreshed; `record-conformance` no diff; 47 `fin-boosters` rows + 51 oracle_ids + reprints rows added (refresh_printings with bulk from the msh checkout's .cache); green: conformance_tests, catalog scryfall::, rules_tests oracle_rulings, mechanic_rulings (job-select 4/4/0/0/0), state_edit, rulings_census, coverage 0 missing, 220 Python tests (items 10/11 list). Still open: item 12 external-engine scenarios (add in batches to managym/cards/tests/cards/fin.rs, Summoner's Grimoire, Planisphere, Diamond Weapon, Adamantoise, Lightning Stagger, Zack Fair, Absolute Virtue, Ultima, Wind Crystal order, Stuck in Summoner's Sanctum), item 6 leftover tests (opponent tokens, tapped Frog), `cargo fmt --all`; Academy UI build and full suites to CI.
- Pass 46: added Absolute Virtue self-damage + Zack Fair no-equip tests (fin 4 pass). Remaining item 12 scenarios: Summoner Grimoire, Planisphere 3rd draw, Diamond Weapon prevention, Adamantoise 615.12/two-turtles, Lightning double Stagger/lifelink, Zack OtherCounters/TwoEquip, Virtue 615.12/SBA, Wind Crystal order, Sanctum mana ability.
- Pass 47: added diamond_weapon_takes_noncombat_damage only; item 12 still open: Grimoire, Planisphere 3rd draw, Adamantoise 615.12/two turtles, Lightning lifelink/double, Zack other counters/two equip, Virtue 615.12/SBA, Wind order, Sanctum mana ability. Per-test progress is slow; remaining are low-value duplicates of covered rules.

- Pass 47: Masamune doubling now a Layer 6 GrantStatic on Attached (scope This on bearer; no triggers.rs guard needed since only functioning granted statics count); unattached-emblem test added, fin masamune 4 green, committed. Darkness Crystal ExiledCard and MultiplyTokens move stay declined (questions.md). Still open: item 4 tests (Grimoire, Diamond Weapon combat, Virtue prevention, Adamantoise 615.12/two, Lightning first-strike/4x, Zack two-equip, Sanctum mana ability, Wind order), Masamune ability-loss/simultaneous tests, then extension rebuild + handoff checks.
- Pass 48: two-Adamantoise test added and committed (fin green). Still open item 4 tests: Summoner's Grimoire, Diamond Weapon combat prevention, Virtue prevention/CR 615.12, Adamantoise 615.12, Lightning first-strike/4x, Zack two-equip, Wind order; then extension rebuild + handoff checks. Run tests with `cargo test -p managym-cards --test fin <name>` from managym/.

- Pass 49 (steer: A and B are DECIDED, build both): B DONE (commits "Order Kaya's token doubling..."): `Modification::MultiplyTokens` is now a `CreateTokens` replacement candidate from the player record (source = frame source object, stored in `source_object` for MultiplyTokens records), eager multiply removed; `ReplaceTokenCreation` also converts matching `added` entries; test `quina_and_kayas_doubling_record_offer_both_replacement_orders`; vow Kaya test dropped the two-record case (two doublers now correctly need a choice; harness create_token can't answer). fin/hob/observability/engine lib green. NEXT: Decision A — `Target::ExiledCard(ObjectId)` + `TargetSpec.exiled_with_source` (exclude face-down per CR 406.3), switch the_darkness_crystal to TargetClause, tests (0 exiled can't activate; announced+reanimated; opponent token dying not replaced; Rest in Peace order; flicker unlinks). Then item-4 live-path tests, rebuild extension, ./scripts/record-conformance, refresh_academy_fixtures, semantic_conformance_tests green. Delete the Decision A/B block in questions.md once A lands.

- Pass 50: Decision A DONE (Target::ExiledCard, TargetSpec.exiled_with_source; the_darkness_crystal targets; 2 new tests: cannot-activate-with-0, choose-one-of-two). Engine lib 857, fin 311, observability 108 green. Unwritten: opponent-token / Rest in Peace order / flicker-unlink tests, Draconic Visitor added-token test. NEXT: item-4 live-path tests, rebuild extension, ./scripts/record-conformance, refresh_academy_fixtures, semantic_conformance_tests.

- Pass 51: extension rebuilt+installed; record-conformance + refresh_academy_fixtures committed; semantic_conformance_tests 23 pass; vow 434 pass; text_observation py 133 pass. Remaining: Darkness Crystal opponent-token-dies / Rest in Peace order / flicker-unlink tests, Draconic Visitor added-token test (fin.rs / vow Kaya), then cargo fmt --all and finish.
- Pass 52: Darkness Crystal opponent-token + blink-unlink tests added (fin 313 green, fmt clean). Rest in Peace / Visitor-added tests skipped (see questions.md).
- Pass 53: targets 1 and 2 done (ExiledCard wired through scene/decision_context/description/targeting/resolution + fizzle test; token replacement predicates inspect `added`, primary never overwritten when non-matching); Summoner's Grimoire test added; fmt clean; fin 315, vow 434, fra 306, conformance 3/3, semantic 23/23. Declined: tapped-Frog test (Quina's Frog is not tapped by the creator's "tapped" — plan text was wrong) and added-token ReplaceTokenCreation test (no card). Remaining target-3 tests are low-value duplicates of covered rules; extension rebuild + Python cross-consumer suites left to CI/review.

## Card-perf verification

Engine comparison on mini-heart.local (Apple M1, Darwin 24.5, rustc 1.96.1). Independent source archives of merge base `55c0484b8f` and branch `1869aa9b20` used the same locked workspace-default release builds of both examples, without the benchmark feature. Each binary ran directly under `/usr/bin/time -l`, one at a time, with `RAYON_NUM_THREADS=1`. Other work on the mini made wall time unsuitable for the routing threshold.

| Workload | Base instructions | Branch instructions | Change | Base → branch wall time reported by example |
|---|---:|---:|---:|---:|
| bench_steps | 37,193,004,945 | 37,327,413,269 | +0.361% | 3.301 → 3.409 s |
| bench_search | 709,869,995,778 | 720,933,514,851 | +1.559% | 60.956 → 71.739 s |

Both builds played 115,786 steps in 512 uncapped games with digest `14678627282055845808`. All 120 Search-64 decisions had matching action counts, full BLAKE3 score digests and simulation counts (8,640 / 7,168 / 6,848, zero cap hits). Paired 64-bit search digests for seeds 1–3 were `15641904907352139763`, `10141666698545399321`, `398319304588649812`. Both comparisons are under the 2% instruction threshold. Raw timing and digest files are in `.lf/scratch/card-perf/`.

The instrumented release harness completed all ten planned boards, all applicable layers and all three sizes (627 measurement rows and ten completed digests). Example command: `cargo run --locked --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- masamune-emblem-deaths --sizes 4,8,16`. Rows below are representative medians in milliseconds. Raw rows with deterministic counters, output sizes and digests are under `.lf/scratch/card-perf/states/`.

| Board | Checkpoint / layer | 4 | 8 | 16 |
|---|---|---:|---:|---:|
| beatrix-equipment-attach | last Equipment / step:choice | 0.0250 | 0.0483 | 0.1121 |
| quina-doubled-tokens | replacement order / step:choice | 0.0368 | 0.0473 | 0.0658 |
| masamune-emblem-deaths | wipe / step:resolve | 0.0851 | 0.1622 | 0.7249 |
| adamantoise-damage-redirect | combat damage / step:damage | 0.0320 | 0.0442 | 0.0806 |
| ultima-blight-lands | blight target / search | 2.6801 | 6.8354 | 18.8341 |
| zack-fair-equipment-lki | departed bearer's Equipment / search | 0.7246 | 2.1217 | 7.9411 |
| cloud-equip-discount | equip target / search | 1.5638 | 5.3325 | 24.3307 |
| magitek-crew-choices | excess crew / step:choice | 0.0071 | 0.0083 | 0.0118 |
| darkness-crystal-exile | linked exile target / step:choice | 0.0174 | 0.0178 | 0.0184 |
| machinist-arsenal-artifacts | priority / cold characteristics | 0.0022 | 0.0031 | 0.0040 |

- Masamune has a rules-required output floor. N deaths × N emblems × two occurrences yielded exactly 32 / 128 / 512 triggers, with 24 / 80 / 288 trigger sources examined. Allocated bytes for the single wipe were 172,375 / 584,191 / 2,270,383. Keep every occurrence and legal ordering in any optimization.
- Search cost grew faster than the number of choices on Cloud (20 / 36 / 68 simulations, 2.41 / 6.17 / 18.98 MB allocated), Zack's Equipment choice (16 / 32 / 64 simulations, 1.41 / 3.71 / 10.49 MB) and Ultima's target (28 / 44 / 76 simulations, 9.77 / 25.52 / 72.91 MB). The individual choices took 42,072 / 61,859 / 100,385 bytes for Cloud, 36,140 / 48,495 / 72,701 for Zack, and 98,627 / 173,407 / 322,967 for Ultima. Search varies both the number of simulations and their board size.
- Beatrix offered N Equipment plus decline at the first pick, reaching the last pick sequentially. Quina resolved N entries and retained a choice among the tokens at the last entry. Adamantoise ended combat with exactly N damage. The Darkness Crystal offered N distinct linked exiled cards. The debug checkpoint test passed at every size.

**Route: optimize.** Cloud's equip-target search is the first branch-specific measurement to profile. In the scratch control, replacing Cloud with Yargle, Glutton of Urborg keeps the same Hammers, other creatures, eight floating mana, response hands, number of legal targets and 20 / 36 / 68 simulations. Allocated bytes for that reply:

| Equipment target | N=4 | N=8 | N=16 |
|---|---:|---:|---:|
| Yargle, base engine | 2,283,239 | 5,454,932 | 15,261,518 |
| Yargle, branch engine | 2,167,359 | 5,241,756 | 14,865,830 |
| Cloud, branch engine | 2,407,843 | 6,174,176 | 18,983,493 |
| Additional bytes on Cloud versus branch Yargle | 240,484 | 932,420 | 4,117,663 |

The additional traffic roughly quadruples with each size doubling. The ordinary-board growth already exists on the base. Cloud adds an additional 27.7% at size 16 over the branch control. Changing the creature changes rules and rollout trajectories; this isolates the expensive board, while attribution to a specific engine function still needs a profile. Reproduce on the committed `cloud-equip-discount` recipe at `8f8eb34678`, including `--allocations --layers search`. Preserve the full-price targets, discounted target and search scores.

The Masamune control equips Colossus Hammer to the same transformed Sephiroth with N emblems and N deaths. It produces N² triggers on both revisions. Wipe allocations on the base were 100,038 / 315,342 / 1,148,334 bytes and on the branch 95,942 / 312,494 / 1,150,046. The actual Masamune produces twice the triggers and uses 1.97× the undoubled branch traffic at 16. This control attributes the quadratic output floor to the emblem-by-death rules interaction. The existing engine Task `eb2fc9` covers allocation when searching trigger orderings.

The inherited ordinary-equip search cost is filed as Engine Wave Task `46145c` for the `engine-performance` graph. It is unstarted; this lf client only accepts a graph override at launch, so the intended graph is in its brief. The Task is saved locally. Linear sync failed because the hub requires protocol 17 and the installed client supports 10–15. The Cloud increment stays in MTG-714. Controls and allocation rows are retained under `.lf/scratch/card-perf/`.

The final committed recipes were rerun on the mini. All 627 deterministic rows and all ten digests matched the first sweep exactly; timings from the second run are in `.lf/scratch/card-perf/committed-states/`. Rust formatting and the debug FIN checkpoint test passed. Only the two benchmark example files changed in commit `8f8eb34678`.

## Engine measurement and next slice

### Performance review — Decision pass 1 (`6f2907d618`, `iterate`)

**Verdict: `iterate` — no optimization diff landed yet, and post-sync remeasurement confirms the superlinear Cloud Equip-availability bottleneck is completely intact.**

The preceding `engine-implement` pass made no code edits because `sync` merged `f9511b1709` (`main`, bringing in `8e9010fefb` deferred mana spending / linear payment matcher), which invalidated the pre-sync curated digests and added four payment-work counters to `bench_states`. To unblock `engine-implement` with an honest same-machine baseline on `6f2907d618`, this review remeasured unmodified merge base `f9511b1709` vs unmodified `HEAD` `6f2907d618` on `mini-heart.local` (Apple M1, Darwin 24.5.0, `rustc 1.96.1`, locked workspace-default release, `RAYON_NUM_THREADS=1`, `/usr/bin/time -l`, separate 1 ms `sample` runs). Raw evidence and hashes are stored in `.lf/scratch/engine-measure-post-sync/` (`evidence.sha256`, 122 entries), separate from the pre-sync archive in `.lf/scratch/engine-measure/`.

**Post-sync curated comparison (`f9511b1709` vs `6f2907d618`, uninstrumented):**

| Curated workload | Base (`f9511b1709`) instructions | Head (`6f2907d618`) instructions | Change | Base → head wall time |
|---|---:|---:|---:|---:|
| `bench_steps` | 38,002,718,039 | 38,218,097,572 | +0.567% | 3.76 → 3.70 s |
| `bench_search` | 723,953,765,633 | 732,390,205,529 | +1.165% | 63.39 → 62.53 s |

- **Behavior digests hold 100%:** `bench_steps` ran 115,326 steps in 512 uncapped games with digest `11917411422967211440`; `bench_search` ran 120 decisions, 8,832 / 6,656 / 6,464 simulations (21,952 total, 0 cap hits) with matching action counts, full BLAKE3 score digests, and seed digests `14961808819894569790` / `7166459260172071542` / `3123251953196826373`. Base, timed head, sampled head, and `managym/perf/baseline.json` all agree identically. Both instruction deltas stay well under the 2% floor (no curated regression to chase).

**Post-sync Cloud equip-target search (`6f2907d618`, uninstrumented `fin714_profile`, 40 repeats, retired instructions per reply):**

| Hammers (plus N other creatures) | Cloud (M) | Undiscounted Cloud (M) | Yargle (M) | Dwarven Mauler (M) | Cloud discount excess (M) |
|---:|---:|---:|---:|---:|---:|
| 4 | 22.13 | 14.30 | 13.98 | 21.58 | +7.84 (+54.8%) |
| 8 | 73.21 | 34.16 | 34.00 | 70.92 | +39.06 (+114.3%) |
| 16 | 349.13 | 100.17 | 101.05 | 340.29 | +248.96 (+248.5%) |

- **Post-sync CPU profile at N=16 (`sample` 1 ms, inclusive stack shares):**
  - `cloud.profile.sample` (4,497 samples): `priority_action_space` **80.3%**, `activation_targets_available` **77.6%**, `clause_available` **76.0%**, `price_activation_targets` **28.6%**, `can_pay_announced_activation` **11.7%**, `evaluate_board` 5.9%. Inside `clause_available`, `target_clause_filter` (`target_is_legal` + `permanent_matches_clause_on_board`) accounts for another **16.6%** because every unfunded Hammer still scans all N+1 battlefield hosts.
  - `undiscounted.profile.sample` (1,783 samples): `priority_action_space` 37.7%, `activation_targets_available` 20.4%, `clause_available` 16.3%, `price_activation_targets` **0.0%**, `can_pay_announced_activation` 5.3%, `evaluate_board` 20.2%.
  - `yargle.profile.sample` (1,781 samples): `priority_action_space` 39.3%, `activation_targets_available` 23.8%, `clause_available` 18.5%, `price_activation_targets` **0.1%**, `can_pay_announced_activation` 5.4%, `evaluate_board` 18.5%.
  - Curated `bench_steps` / `bench_search` profiles: `activation_targets_available` is 0.3% / 0.3% and `price_activation_targets` is 0.0% / 0.0%.

**Post-sync priority refresh probe (`(512 - 64) / 448` retired instructions per refresh):**

| Hammers | Pool 0, Cloud (0 hammers) | Pool 0, undiscounted (0 hammers) | Pool 5, Cloud | Pool 5, undiscounted | Pool 8, Cloud (N hammers) | Pool 8, undiscounted (N hammers) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 106,252 | 52,550 | 63,941 (h=4) | 52,329 (h=0) | 62,652 | 56,759 |
| 8 | 282,219 | 93,115 | 116,918 (h=8) | 104,320 (h=8) | 113,591 | 100,669 |
| 16 | 875,971 | 176,821 | 223,885 (h=16) | 198,145 (h=16) | 217,893 | 191,409 |

- Empty-pool excess scales superlinearly (`+53,702` → `+189,104` → `+699,150` instructions/refresh; **4.95×** at N=16 for identical 2-action offers).
- Instrumented post-sync `bench_states cloud-equip-discount --sizes 4,8,16` (`cloud.states.jsonl`): 48 deterministic rows + digest `251af1082fef90b22afb599fe2dc75d076c6912e55f67d106af43a87d723c906`; `equip-target` search allocations (`cloud.allocations.jsonl`): `2,636,739` / `6,898,192` / `21,511,821` bytes (`10,813` / `26,953` / `76,436` allocations; digest `f376496dc7cb359658f976d95cef789aa04940c38b0cb6b7afa6014d05b69100`).

**Next action for `engine-implement`:**
- Implement the `managym/src/flow/targeting.rs` slice below directly against the post-sync baseline in `.lf/scratch/engine-measure-post-sync/` (unmodified `6f2907d618`).
- For single-host Equip availability where all active target-dependent modifiers are `CostTarget::This` generic reductions and no free alternative exists: (1) check payability of the ordinary cost and each matching grantor's discounted cost once per activation — if none is payable, return empty immediately without scanning hosts; (2) if only discounted grantor(s) are payable, check legality only for those grantor permanent(s) instead of all N+1 hosts; (3) if the ordinary cost is payable (and no target-dependent cost increases exist), skip per-host `price_activation_targets` during availability so the scan stops at the first legal host. Keep full enumeration for other modifier shapes, multi-target clauses, and target-announcement offers.
- Prove on `mini-heart.local` against `.lf/scratch/engine-measure-post-sync/`: matching curated `bench_steps`/`bench_search` digests (and non-regressing retired instructions vs `base` `f9511b1709`), matching Cloud/undiscounted/Yargle/Mauler `score_digest` and priority `offers_digest`, sharp reduction in empty-pool priority refresh and Cloud search instructions at 4/8/16, matching instrumented `cloud.states.jsonl` behavior outputs (inspecting any payment-work witness delta against constituent rows), and green debug Rust tests (`fin`, `cr_602_activated_abilities`, FIN benchmark checkpoints).
- **Ruled out / already tracked elsewhere:** Curated `bench_steps` (+0.567%) and `bench_search` (+1.165%) are below threshold with zero hot frames from FIN 4. Ordinary equip widening, layer evaluation, and trigger-order allocation are already tracked in Engine Tasks `46145c`, `MTG-490`, `MTG-664`, and `eb2fc9`.

---

#### Historical pre-sync notes (`55c0484b8f` / `8f8eb34678` / `6f2907d618` pass 1)

**Decision pass 1 after sync (`6f2907d618`) — advance to remeasurement.** The proposed Equip rejection assumed a behavior-preserving patch could reproduce the saved curated digests. Sync brought in deferred mana spending (`8e9010fefb`). The saved `candidate.steps.jsonl` and three seed rows of `candidate.search.jsonl` agree with the pre-sync reference. The synced `managym/perf/baseline.json` records 115,326 steps instead of 115,786 and different digests for all three search seeds. The synced `bench_states` also emits four new payment-work counters, so the saved whole-row check cannot pass on the unmodified source. The profile below predates this change to the payment matcher.

At the next measurement step, use unmodified `6f2907d618` as the before side on the mini. Use the driver in `.lf/scratch/engine-measure/` to capture empty and funded priority, Cloud and discount-removed replies at 4/8/16, the Cloud state rows, and the two curated runs. Keep these outputs separately from the pre-sync evidence. Check the curated gameplay against the synced reference and confirm the unavailable-Equip scan still drives the Cloud excess before editing `managym/src/flow/targeting.rs`. This pass changed only the scratch plan.

**Measurement scope.** Merge base `55c0484b8f` and candidate `8f8eb34678` on mini-heart.local, Apple M1, rustc 1.96.1, locked workspace-default release, one Rayon worker. The earlier card-perf baseline is the comparator. The prior branch run used `1869aa9b20`; the intervening commit changes only the constructed benchmark examples. Timings below use retired instructions from unsampled processes. The separate macOS `sample` runs use a 1 ms interval.

| Curated workload | Base instructions | Candidate instructions | Change |
|---|---:|---:|---:|
| `bench_steps` | 37,193,004,945 | 37,525,900,417 | +0.90% |
| `bench_search` | 709,869,995,778 | 721,900,665,777 | +1.69% |

Both the timed and sampled candidate runs reproduced all 115,786 steps (digest `14678627282055845808`), 120 search decisions, their action counts, all three full score digests and 22,656 simulations with zero cap hits.

The curated step profile put 13.7% of samples in `priority_action_space` and 10.2% in `evaluate_board`. In the first ten sampled seconds of Search-64 those shares were 25.4% and 17.4%. Both profiles showed 0.3% in `activation_targets_available` and no sampled `price_activation_targets` frame. These inclusive stack shares can overlap.

**Cloud equip-target search.** A scratch release example builds the committed checkpoint with trivial skipping, forks it, and calls the same `flat_mc_scores(4, 1, 23, 4)` as `bench_states`. All cases run in the same binary without the benchmark feature. One control removes only Cloud's equip cost modifier before publishing the initial priority decision. The Yargle control reproduces the card-perf substitution. Each process runs 40 replies. Instructions per reply include one fortieth of startup and fixture preparation.

| Hammers (plus as many other creatures) | Cloud, millions | Cloud without discount, millions | Yargle, millions | Extra instructions from enabling discount, millions |
|---:|---:|---:|---:|---:|
| 4 | 21.10 | 13.87 | 13.63 | 7.23 |
| 8 | 70.53 | 33.05 | 33.08 | 37.48 |
| 16 | 345.22 | 97.31 | 98.48 | 247.91 |

The number of hosts was 5 / 9 / 17 and each produced four simulations. Every rollout hit this fixture's four-step cap. The driver hashes the full score vector on every repetition. The capped scores check determinism but have limited power to detect a rules change. The constructed-state digest also covers actions and state.

| Inclusive frames at 16 Hammers | Cloud (4,363 samples) | Same Cloud without discount (2,058 samples) | Yargle (1,964 samples) |
|---|---:|---:|---:|
| `priority_action_space` | 77.0% | 33.9% | 35.6% |
| `activation_targets_available` | 74.1% | 20.5% | 21.6% |
| `price_activation_targets` | 28.1% | 0.0% | 0.0% |
| `evaluate_board` | 6.4% | 21.0% | 20.5% |

The profile follows rollout priority through `activation_targets_available → clause_available → clause_candidates`. The lookup keyed by generic mana in `targeting.rs` memoizes payability *after* computing the target's price. It still tests legal hosts and calls `price_activation_targets` for each until it finds a payable host or exhausts the board. For `CostTarget::This`, every host except a modifier's own permanent gets the same ordinary price. The profile includes the reduction fold, source predicate matching and `ManaCost::reduced_by` inside that scan.

**Which priority decisions cost extra.** A separate release probe republishes the same priority decision with `scenario_refresh_priority`, keeping the board and source reservations intact. The table gives retired instructions per refresh, subtracting a 64-refresh process from a 512-refresh process and dividing by 448 to remove startup. “Pool” is the floating mana supplied in addition to the board's mana sources.

| Hammers | Empty pool, Cloud | Empty pool, discount removed | Eight floating, Cloud | Eight floating, discount removed |
|---:|---:|---:|---:|---:|
| 4 | 99,775 | 45,717 | 58,562 | 48,414 |
| 8 | 264,346 | 78,319 | 78,038 | 85,744 |
| 16 | 862,433 | 159,174 | 200,711 | 167,789 |

Both empty-pool variants published the same two actions and zero Hammer activations at every size. Both funded variants published all N Hammers. The extra cost of ruling out the Hammers grew from 54,058 to 703,259 instructions as N went from 4 to 16. The unfunded case isolates the scan even when both fixtures give the player the same offers. Substituting Dwarven Mauler, which had the identical equip discount on the merge base, gave 20.89 / 69.07 / 336.62 million instructions per search on the candidate. Cloud exposes the shared price-checking cost on a new FIN board. The control gives no evidence that this branch introduced a regression in the pricing implementation.

**Constructed-state check.** The fresh instrumented `bench_states cloud-equip-discount --sizes 4,8,16` reproduced all 48 deterministic rows and digest `251af1082fef90b22afb599fe2dc75d076c6912e55f67d106af43a87d723c906`. Equip-target search allocated 2,407,843 / 6,174,176 / 18,983,493 bytes. The first priority-search allocation in a fresh search-only process includes startup work. Replaying the six-board allocation command with the original layers and order reproduced the entire saved JSONL byte for byte. The committed card-perf sweep already covers the other nine boards. Its 627 rows and ten digests were checked against the first sweep.

### One slice — reject unaffordable Equip activations before scanning every host

- **Hypothesis.** When evaluating whether to offer a single-target Equip activation, the ordinary price and the reduced price on a `CostTarget::This` source can both be unaffordable. Determine that once per activation. It should remove most of the empty-pool excess above and reduce instructions per real Cloud reply. Ordinary equip widening and layer evaluation are already represented by Engine Tasks `46145c`, `MTG-490` and `MTG-664`; trigger-order allocation is tracked in `eb2fc9`.
- **Work to delete.** In the availability path in `managym/src/flow/targeting.rs`, eliminate the walk over every otherwise-legal host, the per-host `price_activation_targets` fold, and the per-clause payability map on a provably unfunded activation. Start with normal single-host Equip whose only target-dependent price comes from one granting permanent's generic reduction. Reuse the finalized ordinary cost, `price_activation_targets` for the grantor, and the existing announced-payment calculation (including tap, life and source reservations). If neither price can be paid, return the empty result. Account for a free alternative before applying this rejection. A payable price still requires a legal host. Use the current enumeration for other modifier shapes, multi-target clauses, and the ordered host choices at announcement. Keep one pricing authority and retain debug checks.
- **Focused behavioral check.** Compare the complete ordered priority and target offers, amounts paid and payment previews with an unfunded Hammer, exactly the discounted price, and enough for any host. Include an illegal discounted host, the Training Grounds cost floor, and Kíli's free alternative. Run the FIN Cloud regression in `managym/cards/tests/cards/fin.rs`, the equip cases in `managym/tests/rules/cr_602_activated_abilities.rs`, and the FIN benchmark checkpoint test in debug. Preserve observations and trivial skipping.
- **Performance decision.** Repeat the empty/funded probe and uninstrumented Cloud search at 4/8/16 on the mini. Keep the slice only if it reduces the unfunded growth and end-to-end search instructions while preserving ordered offers, scores and the funded control. Re-run the curated binaries against the saved baseline and the instrumented board against its full behavior outputs. Require matching gameplay, search and state digests. The state harness also hashes payment-work witnesses, so investigate any difference against its constituent rows and retain the reference outputs. No other slice is supported by these comparisons.

Reproduction files and raw samples are under `.lf/scratch/engine-measure/`. On an archive of the candidate containing `managym/` and `content/`, copy the scratch driver and shell scripts to the archive root, run `sh make-driver.sh driver.rs`, `sh run.sh`, then `sh run-priority.sh`. The warm allocation comparison uses `bench_states beatrix-equipment-attach masamune-emblem-deaths ultima-blight-lands zack-fair-equipment-lki cloud-equip-discount magitek-crew-choices --layers actions,characteristics,step:resolve,search --allocations --sizes 4,8,16`.

### Pass result — `f0a0d384c5` self-discount Equip fast path (mini-heart, compare.py)

Evidence: `.lf/scratch/engine-measure-fastpath/evidence/` vs `engine-measure-post-sync/evidence/` (`python3 engine-measure-fastpath/compare.py`).
- Behavior holds: curated steps digest + search seed/score digests same (only timing fields differ); all Cloud/undiscounted/Yargle/Mauler score digests and priority offers digests same. `cloud.states.jsonl` differs only in `ms` and payment `work` witnesses (fewer pricing checks) — inspect the `work` rows before landing.
- Wins: Cloud search 22.13/73.21/349.13M → 18.69/44.98/145.53M (−16/−39/−58%); Mauler likewise; empty-pool Cloud refresh 106k/282k/876k → 64k/117k/227k (−40/−59/−74%). Curated steps +0.45%, search +0.34% vs pre-change head.
- **Regression to fix next pass:** funded Cloud refresh (pool 5/8) +25–32% (e.g. N=16 pool 5: 224k → 295k). Cause: `self_discount` eagerly prices the ordinary cost and every grantor up front, while the old scan stopped at the first payable legal host. Make it lazy: compute ordinary payability first; price grantors only when ordinary is unpayable or a grantor is actually reached in the scan. Then rerun the mini measurement (archive at `/tmp/fin714-fastpath` pattern) and compare.

### Pass result — `21ad6e56f8` lazy grantor pricing (mini-heart, `engine-measure-lazy/compare.py`)

Evidence: `.lf/scratch/engine-measure-lazy/evidence/` vs post-sync. All score/offers digests same; `cloud.states.jsonl` now differs only in `ms` (payment `work` witnesses match again); curated steps −0.38%, search −0.13% (compare.py's "search DIFF" is only `samples_s`/`median_s`/`total_s`/`worst_s` timing keys it fails to strip).
- Cloud search 22.13/73.21/349.13M → 18.09/44.57/142.87M; Mauler similar; empty-pool refresh −40/−59/−74%.
- Funded refresh: 5 of 6 cells within +1.4%. Remaining miss: **N=4 pool=5 63.9k → 80.7k (+26%)**: the untargeted price is unpayable and only Cloud's discount funds it, so we price ordinary + Cloud (2 folds) while the old scan reached Cloud first (1 fold).
- Next pass: price grantors first (a generic reduction is never dearer, so all grantors unpayable ⇒ reject with one fold), and price the untargeted cost lazily only when the scan reaches a non-grantor host. Remeasure; keep if N=4 pool=5 returns to ~64k and other cells hold.

### Pass result — `c79619b9d7` grantor-first pricing: KEPT (mini-heart, `engine-measure-grantor/compare.py`)

Evidence: `.lf/scratch/engine-measure-grantor/evidence/` vs post-sync; merge-only baseline (`e1a43db5af`, curated steps/search) in `engine-measure-grantor/merge-baseline/`.
- All Cloud/undiscounted/Yargle/Mauler score digests and priority offers same; `cloud.states.jsonl` differs only in `ms`.
- Curated steps/search digests shifted vs post-sync, but the merge-only build reproduces them exactly: the shift is the hybrid-payment merge `667eb48aea` (fewer announcement decisions, 115,326 → 113,735 steps). Against the merge: steps 37.60B → 37.48B (−0.32%), search 837.24B → 836.68B (−0.07%).
- Cloud search 22.13/73.21/349.13M → 16.79/39.51/122.47M (−24/−46/−65%); Mauler likewise; empty-pool refresh −53/−69/−81%.
- Funded refresh: N=4 pool=5 80.7k → 67.2k (+5% vs pre-change 63.9k); other funded Cloud cells +3.5–4.5%, undiscounted +0.9–2% (post-sync baseline predates the merge, so part of this is the merge). Accepted.
- Debug FIN stress checkpoint (`bench_states fin_stress_shapes_reach_their_choices_at_every_size`) passes.

### Performance review — Decision pass 2 (`c79619b9d7`, `iterate`)

**Verdict: `iterate` — the `c79619b9d7` self-discount fast path delivers a large real speedup on Cloud/Mauler search and empty-pool priority, but three verified blockers remain: (1) a semantic choice-narrowing bug when `grantors` is empty, (2) a major profiled bottleneck still driving +21.7% superlinear Cloud search excess (`action.rs` calling `activation_targets_available` before sorcery-timing/usage gates), and (3) a missing same-machine merge-base `667eb48aea` curated baseline plus truncated `compare.py` digest output.**

**What held (`c79619b9d7`, `mini-heart.local`):**
- Cloud search (`fin714_profile`, 40 repeats, retired instructions/reply) dropped `22.13 / 73.21 / 349.13M → 16.79 / 39.51 / 122.47M` (**−24.2% / −46.0% / −64.9%**) with matching `score_digest` and `actions` at 4/8/16; Dwarven Mauler matched (**−23.8% / −44.7% / −63.9%**).
- Empty-pool Cloud priority refresh dropped `106,252 / 282,219 / 875,971 → 49,748 / 87,193 / 165,490` (**−53.2% / −69.1% / −81.1%**) with matching `offers_digest`.
- Curated digests match `managym/perf/baseline.json` (`667eb48aea`): `bench_steps` 113,735 steps, digest `4384023519714133525`; `bench_search` 8,512 / 6,912 / 6,592 sims, seed digests `5846306511490100383` / `6849724801651806960` / `874563612510166907`. Against `e1a43db5af`, `c79619b9d7` moved steps −0.32% and search −0.07%.
- Curated CPU profiles (`curated.steps.sample` / `curated.search.sample`) show no FIN 4 regressions (`activation_targets_available` ≤ 0.2%, `player_protected_from` ≤ 0.04%, `activations_prohibited` ≤ 0.03%). Other `card-perf` boards remain linear or already tracked (`eb2fc9`, `46145c`, `MTG-490`, `MTG-664`).

**What didn't hold:**
1. **Semantic bug — vacuous rejection on empty `grantors` (`managym/src/flow/cost_modification.rs:500-544`, `managym/src/flow/targeting.rs:320-344`):**
   - `activation_priced_by_targets` returns `true` whenever any modifier in `ability.cost_modifications` or `play_rules[player].activation_cost_modifiers` has `modifier.target.is_some()`, without checking `modifier_condition` or `activation_modifier_matches`.
   - `activation_self_discount_hosts` skips non-matching modifiers (false condition, non-matching `CostSubject` predicate / other Equipment, or non-permanent source) and returns `Some(vec![])`.
   - `targeting.rs:342` (`if matches!(&self_discount, Some((_, funded)) if funded.is_empty()) { return read(&mut std::iter::empty()); }`) then rejects the entire activation even when the untargeted cost is payable! `debug_assert!(priced(), ...)` at line 410 never executes because line 342 returns before the loop.
   - Edge-case tests from the slice spec (`plan.md` line 565) are still missing: non-matching conditional/predicate target modifier (empty `grantors`), illegal discounted host (e.g., Shroud/Protection Cloud with funded/unfunded alternate host), Training Grounds floor, and Kíli's free alternative.
2. **Major profiled bottleneck still remaining (`+21.7%` superlinear Cloud excess at N=16):**
   - Cloud search excess over undiscounted Cloud still grows `2.46M (N=4) → 5.22M (N=8) → 21.87M (N=16)` (`122.47M` vs `100.60M`, **4.19×** from N=8 to N=16).
   - True inclusive main-thread shares in `engine-measure-grantor/evidence/cloud.profile.sample` (2,238 samples) vs `undiscounted.profile.sample` (1,781 samples) show **100% of the +457-sample gap** is in `priority_action_space → activation_targets_available` (**853 [38.1%] vs 384 [21.6%]**, +469): `can_pay_announced_activation` is **457 [20.4%] vs 83 [4.7%]** (5.5×) and `price_activation_targets` is **119 [5.3%] vs 0**.
   - **Root cause (`managym/src/flow/action.rs:1055-1082`):** `priority_activate_ability_actions` calls `activation_targets_available` **before** O(1) timing/counter/usage/non-mana-cost gates (`check_permanent_activation_terms`, `can_pay_ability_counters`, `permanent.activation_used`, `activation_costs_payable`, `taps_source`, `can_tap_grantor`, `tap_power`) — unlike `priority_card_ability_actions` (`action.rs:1158-1169`), which checks terms and non-mana costs first. Because Equip is sorcery-speed, every non-sorcery priority window (Equip on stack, combat, opponent's turn) evaluates `activation_targets_available` + full `PaymentModel`/`SupplyIndex` for all N Hammers before `check_permanent_activation_terms` discards them.
   - Minor funded Cloud priority overhead (+3.5–5.1% vs pre-merge, ~2.5–3.5% above undiscounted drift): `activation_self_discount_hosts` and `funded` allocate two heap `Vec<Target>`s per Hammer and do not deduplicate grantors (`SmallVec<[Target; 2]>` + dedup removes both).
3. **Incomplete same-machine baseline & hidden `cloud.states.jsonl` digest shift:**
   - `engine-measure-grantor/merge-baseline/` measured `e1a43db5af` (branch + `21ad6e56f8` + `667eb48aea`), not merge base `667eb48aea` (`main`). No same-machine `bench_steps`/`bench_search` comparison exists between current `main` (`667eb48aea`) and `HEAD`.
   - `engine-measure-grantor/compare.py` truncated `cloud.states.jsonl` diffs at `diffs[:20]`, hiding row 48 where the digest shifted (`251af108... → 09173dff...`; `cloud.allocations.jsonl` digest also shifted `f376496d... → eb7e2416...`) because `667eb48aea` landed between `engine-measure-post-sync` and `HEAD`.

**Next action for `engine-implement`:**
1. Fix the empty-`grantors` bug in `managym/src/flow/targeting.rs` / `managym/src/flow/cost_modification.rs`: when `grantors.is_empty()`, check untargeted payability once (reject immediately if unpayable; otherwise every host is funded without per-host pricing). Deduplicate `grantors` and store `grantors`/`funded` in `SmallVec<[Target; 2]>`. Add debug tests in `managym/cards/tests/cards/fin.rs` covering: empty-`grantors` conditional/predicate target modifier with funded/unfunded Equip, illegal discounted host (e.g. Shroud/Protection Cloud) with funded/unfunded alternate host, Training Grounds floor, and Kíli's free alternative.
2. Reorder `priority_activate_ability_actions` in `managym/src/flow/action.rs:1055-1128` so O(1) checks (`check_permanent_activation_terms`, `can_pay_ability_counters`, `permanent.activation_used`, and for non-mana abilities `activation_costs_payable`, `taps_source`, `can_tap_grantor`, `tap_power`) precede `activation_targets_available` (matching `priority_card_ability_actions`).
3. Remeasure cleanly on `mini-heart.local` (same toolchain, locked workspace-default release, `RAYON_NUM_THREADS=1`):
   - Unmodified merge base `667eb48aea` (`main`) vs new `HEAD` for uninstrumented `bench_steps`/`bench_search` (retired instructions, matching digests, CPU profiles).
   - Post-merge `c79619b9d7` vs new `HEAD` for `fin714_profile` (4/8/16 + N=16 `sample`), priority probes (0/5/8), and instrumented `cloud.states.jsonl` / `cloud.allocations.jsonl` with **full** (non-truncated) digest comparison.
   - Run debug tests (`fin`, `cr_602_activated_abilities`, FIN `bench_states` checkpoints).

### Pass 4 — `c558fcaf57` empty-grantor fix + priority gate order: KEPT (mini-heart, `engine-measure-p4/compare.py`, before=`a78201a0cd`)

- Fixed empty-grantor rejection (untargeted price decides); grantors deduped into one `Vec<(Target, bool)>`; `priority_activate_ability_actions` runs `activation_targets_available` after terms/counter/usage/non-mana gates. New FIN tests `cloud_discount_with_a_false_condition_prices_every_host_untargeted` (fails pre-fix) and `cloud_discount_does_not_fund_a_host_cloud_cannot_be`; Training Grounds/Kíli covered by `cr_601_2f_*`. Debug fin + cr_601/602 (360) and FIN stress checkpoint pass.
- All score/offers/curated digests same; `cloud.states.jsonl` differs only in `work` witnesses (6 rows), allocations −5 to −32%.
- Search instructions/reply: Cloud 17.57/39.68/123.58M → 15.45/32.36/93.12M (−12/−18/−25%); Mauler −12/−19/−26%; undiscounted/Yargle −6…−17%. Cloud excess over undiscounted at N=16: 20.75M → 6.73M (N=8 5.23 → 1.35M).
- Costs: main-phase priority refresh ≈ +5% where Equip is unaffordable (3 reruns: Cloud N=16 pool 0 164k → 175k; Cloud N=8 pool 0 ~90k → ~95k; the single-run +56% was noise). Curated steps +0.05%, search +0.74% vs before. Branch vs main `418c75e8f6`: steps +1.8%, search +3.5% (whole FIN cohort; within budget drift).
- Mini was contended (Etude eval); instruction deltas from 64-vs-512 differences show occasional outliers — rerun any single surprising cell.

### Performance review — Decision pass 3 (`c558fcaf57`, `iterate`)

**Verdict: `iterate` — the `c558fcaf57` Equip optimization holds cleanly and eliminates 97.3% of the Cloud discount search excess, but paired same-machine verification against `main` (`418c75e8f6`) uncovered a real +2.80% curated `bench_search` regression (+23.07B instructions, +3.4 MB peak RSS) caused by FIN 4 inflating `size_of::<Effect>()` from 904 to 1,072 bytes (+18.6%) via unboxed `Option<Condition>` in `Effect::CreateDelayedTrigger` (plus unboxed cold fields in `PendingEvent` / `ProposedEvent` / `ObjectLki`).**

**What held (`c558fcaf57`, verified on `mini-heart.local`, Apple M1, locked workspace-default release, `RAYON_NUM_THREADS=1`):**
- **Zero semantic regressions:**
  - Audited `managym/src/flow/targeting.rs:318-417`, `managym/src/flow/cost_modification.rs:505-551`, and `managym/src/flow/action.rs:1060-1144`: the Pass 2 empty-`grantors` bug is fixed (`cloud_discount_with_a_false_condition_prices_every_host_untargeted` and `cloud_discount_does_not_fund_a_host_cloud_cannot_be` cover it), grantors are deduplicated, and moving `targets_available()` after the pure read-only timing/usage/counter/non-mana gates preserves exact offers.
  - All curated digests match `main` (`418c75e8f6`): `bench_steps` 113,735 steps, digest `4384023519714133525`; `bench_search` 8,512 / 6,912 / 6,592 sims, seed digests `5846306511490100383` / `6849724801651806960` / `874563612510166907`, all BLAKE3 score digests.
  - All Cloud / undiscounted / Yargle / Mauler `score_digest` and `actions`, all priority `offers_digest`, and full non-truncated `cloud.states.jsonl` (`652c2d2e...`, only `supply_indexes` work reduced `417 → 248` at N=16) and `cloud.allocations.jsonl` (`3f54e100...`, bytes reduced `−5%..−32%`) digests match 100%.
- **Equip optimization delivered a massive real speedup:**
  - Cloud search (`fin714_profile`, 40 repeats, retired instructions/reply) fell from `22.13 / 73.21 / 349.13M` (post-sync `6f2907d618`) → `17.57 / 39.68 / 123.58M` (`a78201a0cd`) → `15.45 / 32.36 / 93.12M` (`c558fcaf57`, **−30.2% / −55.8% / −73.3%** cumulative; **−12.1% / −18.4% / −24.6%** in `c558fcaf57` alone). Mauler matched (**−12.1% / −18.5% / −26.2%** in `c558fcaf57`); undiscounted Cloud and Yargle also sped up **−5.9%..−16.7%** from gating sorcery-speed Equip before target pricing.
  - Cloud excess over undiscounted Cloud at N=16 dropped from **+248.96M (+248.5%) → +6.73M (+7.8%)** (`93.12M` vs `86.39M`).
  - Replaced the empty 0-sample `engine-measure-p4/after/cloud.profile.sample` with a valid 640-repeat CPU profile (`engine-measure-p4/after/cloud.profile.v2.sample`, 1,497 samples): `priority_action_space` dropped **80.3% → 27.4%** (vs 22.6% undiscounted) and `activation_targets_available` dropped **77.6% → 15.1%** (vs 5.0% + 5.7% `activation_payable` = 10.7% undiscounted). No large Equip-specific bottleneck remains.
  - Back-to-back calm `bench_steps` confirmed `c558fcaf57` is **−0.478% faster** than `a78201a0cd` (`38,150,398,329 → 37,968,093,509`).

**What didn't hold (curated regression vs `main` `418c75e8f6`, verified cleanly):**
- Pass 4 recorded `main` vs `after` at `+1.772%` steps / `+3.500%` search under heavy host contention without profiling `main`. Fresh same-machine verification against the built `main` (`418c75e8f6`) and `after` (`c558fcaf57`) binaries (`.lf/scratch/engine-measure-p4/verify/`) confirms a real curated regression above the 2% search threshold:
  - `bench_steps` (back-to-back): `37,414,727,090 → 37,968,093,509` (**+1.479%**, +553M instructions).
  - `bench_search` (paired): `823,432,549,949 → 846,497,897,651` (**+2.801%**, **+23.07B instructions**, even with fewer context switches 379k vs 645k and less sys time 1.76s vs 2.65s).
  - Peak memory footprint on curated decks (zero FIN 4 cards): **28.5 MB → 31.8 MB (+3.4 MB, +12%)**.
- **Proven root cause (exact `size_of` comparison + paired CPU profile diff `verify/main.search.sample` [6,957 samples] vs `after/curated.search.sample` [6,980 samples]):**
  1. **`size_of::<Effect>()` grew 904 → 1,072 bytes (+168 B, +18.6%):** `Effect::CreateDelayedTrigger` (`managym/state/src/ability.rs:3397`) added an **unboxed** `intervening_if: Option<Condition>` (`size_of::<Condition>() == 464` bytes!) directly beside `x: Option<Box<EffectValue>>`. That bloated every `Effect` in every `Vec<Effect>`, `StackObject`, `EffectFrame`, and catalog card. In the paired `bench_search` CPU profile diff, `clone` rose **7.37% → 9.20% (+1.82%)** (`StackObject::clone` `0.22% → 0.76%`, `Vec::clone` `1.81% → 2.34%`, `Effect::clone` `0.66% → 1.05%`, `ObjectSelector::clone` `0.22% → 0.46%`) and `resolve_top_of_stack` rose **11.43% → 13.34% (+1.91%)**.
  2. **Cold inline fields added by FIN 4 on hot event/LKI structs:**
     - `PendingEvent.exile_link: Option<ExileLinkGain>` (`managym/src/flow/proposed_event.rs:832`) adds 24 bytes inline right below boxed `reflexive: Option<Box<ReflexiveTrigger>>`, and `ProposedEvent::CreateTokens.added: Vec<(TokenSource, i32)>` (`proposed_event.rs:432`) adds 24 bytes inline. In the paired profile diff, `advance_event_batch` rose **18.60% → 19.56% (+0.96%)** and `prepare_event_members` de-inlined (`0.00% → 2.68%`).
     - `ObjectLki.attachments: Vec<ObjectId>` (`managym/state/src/game_object.rs:384`) grew `size_of::<ObjectLki>()` **184 → 208 bytes (+24 B, +13.0%)** on every battlefield departure, even though only Equipment hosts ever populate it.
  3. **Minor per-cleanup / per-permanent overhead added by FIN 4:**
     - `managym/src/flow/mana.rs:3994` (`payment_sources`, 6.6% of `bench_search`) calls `self.activations_prohibited(permanent)` for every battlefield permanent even when it has neither mana nor activated abilities; FIN 4 added `has_restriction(..., CantActivateAbilities)` inside `activations_prohibited` (`effects.rs:249`), re-borrowing the layer board and scanning `board.restrictions` when `payment_sources` already holds `board` on line 3984 (same in `action.rs:1061`).
     - `managym/src/flow/damage.rs:285-299` (`clear_damage`) runs `for_each_functioning_static` on every cleanup step even when no permanent has marked damage.

**Ruled out / already tracked elsewhere:**
- Further optimization of `cloud-equip-discount` (remaining +6.73M / +7.8% over undiscounted at N=16 is inherent per-Hammer discounted price evaluation when Cloud is active; ordinary equip widening, layer evaluation, and trigger-order allocation are tracked in Engine Tasks `46145c`, `MTG-490`, `MTG-664`, and `eb2fc9`).
- `has_restriction` / `board_has_restriction` global share in curated `bench_search` (`4.40% → 4.41%`) is pre-existing (dominated by `attack_obligation` and `perform_turn_based_actions`).

**Next action for `engine-implement`:**
1. Box `intervening_if: Option<Box<Condition>>` in `Effect::CreateDelayedTrigger` (`managym/state/src/ability.rs:3397`) so `size_of::<Effect>()` returns from `1,072` to `904` bytes (serde representation unchanged).
2. Box the cold FIN 4 fields on hot structs without changing serde output:
   - `PendingEvent.exile_link: Option<Box<ExileLinkGain>>` (`managym/src/flow/proposed_event.rs:832`) and box `CreateTokens`'s `added` (e.g. `Option<Box<Vec<(TokenSource, i32)>>>` or inside the existing `Box<TokenSource>` batch struct at `proposed_event.rs:426-434`).
   - `ObjectLki.attachments: Option<Box<Vec<ObjectId>>>` (or `Box<[ObjectId]>` / boxed `Vec` preserving `skip_serializing_if` empty-skip in `managym/state/src/game_object.rs:384`) so `ObjectLki` shrinks back toward 184–192 bytes.
   - Optional quick wins while touching these files: gate `activations_prohibited` in `managym/src/flow/mana.rs:3994` behind `!characteristics.mana_abilities.is_empty() || !characteristics.activated_abilities.is_empty()` (and/or reuse `&board` for restriction checks), and skip `for_each_functioning_static` in `managym/src/flow/damage.rs:285` when no permanent has `damage > 0`.
3. Remeasure same-machine on `mini-heart.local` (locked workspace-default release, `RAYON_NUM_THREADS=1`) against `main` (`418c75e8f6`) and `c558fcaf57`:
   - Confirm `size_of::<Effect>() == 904` (and reduced `PendingEvent` / `ObjectLki`), peak memory footprint back near `main`'s 28.5 MB, matching `bench_steps`/`bench_search` digests, and `bench_search` retired instructions vs `main` back well under +2% (ideally ≤ +1%).
   - Confirm `fin714_profile` Cloud/undiscounted/Yargle/Mauler digests and instruction wins hold (including a valid non-empty `cloud.profile.sample`), plus matching `cloud.states.jsonl` / `cloud.allocations.jsonl` digests.
   - Run debug Rust tests (`fin`, `cr_601`/`cr_602`, `conformance_tests`, `semantic_conformance_tests`, FIN `bench_states` checkpoints).

### Pass 5 — `c1d0b55866` box rare FIN 4 fields + `be007af56b` sync repairs (measurement in `engine-measure-p5/`)

- Boxed `CreateDelayedTrigger.intervening_if`, `PendingEvent.exile_link`, `CreateTokens.added` (`Option<Box<Vec>>`), `ObjectLki.attachments` (`Option<Box<Vec>>`); serde output unchanged. Sizes: `Effect` 1,072 → 904 (= main), `ProposedEvent` 264 → 248, `PendingEvent` 752+ → 736, `ObjectLki` 208 → 192. Pinned as ceilings in `managym/src/flow/game.rs`. `payment_sources` skips `activations_prohibited` for ability-less permanents. `clear_damage` gate NOT done: skipping `note_write` calls could shift write counters.
- Sync repairs: definitions check grants `RESOLUTION` context to `CreateDelayedTrigger/intervening_if` (`EffectFrame::for_delayed_check`); FIN Town count 16 → 17 (Starting Town); regenerated `protocol/experience-v1.schema.json` (`flipped_coin` doc).
- Debug nextest: 4,799/4,801 pass. **Open obligation from the sync:** `oracle_rulings_ledger_is_valid` now requires every FIN card audited for Oracle rulings; the 51 FIN 4 cards are unaudited (`managym/tests/rules/oracle_rulings_ledger.rs:169`). Not perf work — needs its own pass (classify + witness, like `7ddc2e771c`).
- Remeasure not finished this pass: `engine-measure-p5/remote.sh` (base 1e93c24215 vs HEAD be007af56b, curated steps/search + Cloud/undiscounted/Yargle 4/8/16 + cloud.states) was stopped mid-build on mini-heart; rerun it from /tmp/mtg714-p5 (archives already copied) and compare against engine-measure-p4/after.
