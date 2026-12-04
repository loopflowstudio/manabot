# MTG-705 Plan — HOB 3: Event History and Payment Provenance

Part of the *The Hobbit* (`HOB`) closure (MTG-702, roadmap Stage 1, order 2).
Reconciled on 2026-12-04 against `main` (`cae2b0cf2`), `.lf/wave/coverage/research/standard-2026-11/sets/hob.jsonl`, `sets/hob.md`, Scryfall Oracle text + first-printing metadata, and the Wizards *The Hobbit* Release Notes and Update Bulletin.

All 48 cards are HOB first printings (`reprint: false`), authored in `managym/cards/src/hob.rs` with directed behavior tests in `managym/cards/tests/cards/hob.rs`. Two new tokens are added to `managym/cards/src/tokens.rs`: `token.dwarf_2_2_r` (2/2 red Dwarf, `thob` `9fcb3a3f-c0d4-43d4-8549-826a38bfa27d`) and `token.bear_2_2_g` (2/2 green Bear, `tc15` `c879d4a6-cef5-48f1-8c08-f5b59ec850de` — distinct from existing 4/4 `token.bear`). Existing `token.treasure` and 1/1 white `token.human_soldier` are reused unchanged.

---

## Cohort audit (48 cards)

Every card was checked directly against `managym/state/src/`, `managym/src/flow/`, `managym/cards/src/tokens.rs`, and `managym/cards/src/hob.rs`.

### 1. Compose directly from today's native rules types (26) — built in Slice 7

- **White (4):**
  - **Belladonna Took** (`hob.belladonna_took`, `88f0c189-c9ed-4ea3-ae62-3d8ac6c7fecf`) — `TriggerCondition::EntersTheBattlefield { subject: TriggerSubject::you_control(CardPredicate::token()) }` + `Effect::OnNthResolutionThisTurn` for `n = 1, 2, 3` (`resolution.rs:1376` increments only on actual resolution, so countered occurrences never advance).
  - **Lake-town Toymaker** (`hob.lake_town_toymaker`, `67304269-c595-4cf0-8dbf-fcb2e9e01fe2`) — `TriggerCondition::beginning_of(TurnStep::Combat, Actor::You)` with `intervening_if` checking `TurnCount::CardsDrawn >= 2`, targeting another creature you control for `+3/+0` and `Keyword::FirstStrike` until EOT.
  - **Magnificent End** (`hob.magnificent_end`, `430c8916-1167-400b-9cad-d301f59d5e5d`) — `StaticAbility::CostsLessIfTargets(TargetCostReduction { predicate: tapped creature, generic: 3, per_counter: None })` + `Effect::deal_damage(5, Target(creature))`.
  - **The Queen of Dale** (`hob.the_queen_of_dale`, `c977fb5f-4436-41d0-af68-93b6d05897e5`) — `TriggerCondition::Casts { who: Actor::Opponent, predicate: CardPredicate::noncreature(), nth: Some(1), targets: SpellTargetFilter::Any }` (`triggers.rs:3204` counts prior matching casts globally for that player this turn) + recruit composition (`Effect::draw_cards(1)`, `Effect::discard(1)`, `Effect::If { condition: Condition::CardsThisWayMatch(CardPredicate::nonland()), then: [Effect::create_tokens("token.human_soldier", 1)], otherwise: [] }`; `decision.rs:3504` binds `EventBinding::ThisWay` across discard replacements).
- **Blue (3):**
  - **Lakeshore Apothecary** (`hob.lakeshore_apothecary`, `abfbb255-a39b-4df5-bfb6-5298584e89f0`) — `Keyword::Vigilance` + `TriggerCondition::Draws { who: Actor::You, nth: Some(2) }` → `+1/+1` counter on `This`.
  - **The Lord of the Eagles** (`hob.the_lord_of_the_eagles`, `fa0554fc-9448-4ae2-8712-4f4f7af3c7b4`) — `Flash`, `Flying` + `StaticAbility::CostsLess { amount: ObjectSelector::each_you_control(flying creature).property(Power, Sum), condition: None }` (`play.rs:871` locks the generic reduction at CR 601.2f before payment, preserving reduction if a flyer is sacrificed while paying).
  - **Uncover the Moon-Letters** (`hob.uncover_the_moon_letters`, `79edf5f6-f6b6-4271-bd2a-14a980f30616`) — `TriggerCondition::casts(Actor::You, CardPredicate::noncreature())` + optional `Effect::Modal` choosing either `[Effect::draw_cards(ObjectSelector::Triggering.property(ObjectProperty::ManaSpent, Aggregate::Sum)), Effect::If { condition: Condition::at_least(EffectValue::CardsDrawnThisWay, 1), then: [Effect::discard(2)], otherwise: [] }]` or decline (`resolution.rs:836` reads `SpellLki`'s actual mana spent, distinguishing cost reductions, taxes, and free/alternative casts; X = 0 draws nothing and skips discard).
- **Black (5):**
  - **Desolation Prowler** (`hob.desolation_prowler`, `63c87009-ff1b-44b9-88b1-e26219094c67`) — `PaymentCost::Life(2)` + `ActivationRestrictions::once_each_turn()` → `+2/+2` until EOT on `This`.
  - **Dreaded Bat-Cloud** (`hob.dreaded_bat_cloud`, `67d52db5-597e-46d5-af39-c3a2de107d30`) — `Flying`, `Deathtouch` + `StaticAbility::CostsLess { amount: 3, condition: Some(Condition::at_least(TurnHistory(EachPlayer, CreaturesDied), 1)) }` (exile replacements never increment `creatures_died`).
  - **Nighthowl Pursuer** (`hob.nighthowl_pursuer`, `d3cbe830-7e95-4019-89c4-cfb36bcf00f8`) — `Menace` + `TriggerCondition::ActiveIf { active_if: power_4_creature_you_control, condition: attacks(This, Object) }` → `+2/+2` until EOT on `This` (per HOB Release Notes, "while" checks only at attack declaration, not again at resolution).
  - **Ravening Warg** (`hob.ravening_warg`, `ea7b5052-b343-466d-879e-2a211657ef0a`) — `Deathtouch` + `ActiveIf` ferocious attack trigger → `gain_life(2)`.
  - **Stir Up Trouble** (`hob.stir_up_trouble`, `fd145e3a-c889-4390-accb-863dbcc845ce`) — `AdditionalCost::Pay(PaymentCost::AnyOf(vec![PaymentCost::Sacrifice(artifact_or_creature), PaymentCost::Mana("{4}")]))` + `Effect::destroy(Target(creature))`.
- **Red (2):**
  - **Desolation of Smaug** (`hob.desolation_of_smaug`, `2462358b-52c8-49b2-8d97-d65a9188f8f7`) — `Effect::deal_damage(3, each non-Dragon creature)` + `Effect::Repeat { count: 4, effect: one_mana_of_any_color(Some(ManaRestriction::spell(["Dragon"]))) }` (4 sequential 5-way color picks instead of a 70-mode flat `Modal`, preserving complete combinations with low branching and exact CR 106.6 Dragon-spell restriction).
  - **Smaug the Magnificent** (`hob.smaug_the_magnificent`, `6a5d8fad-2ffd-4645-8c49-907999b6cecf`) — `Flying`, `Haste` + attack trigger dealing Treasure-count damage to any target + upkeep trigger creating `token.treasure`.
- **Green (4):**
  - **Dancing from Dark to Dawn** (`hob.dancing_from_dark_to_dawn`, `550cd0b6-ca61-4db7-9d20-0b68c48066f9`) — `TriggerCondition::casts(Actor::You, creature)` → `put_counters(Target(creature_you_control), +1/+1, Triggering.property(ManaValue, Sum))` + landfall creating `token.bear_2_2_g`.
  - **Nasty Little Rabbit** (`hob.nasty_little_rabbit`, `96bc7d25-2828-478a-8fe5-a1f4ede8c9c0`) — `beginning_of(Combat, You)` with `intervening_if` power-4 check (checked twice per CR 603.4) → `+1/+1` counter on `This`.
  - **Wargling** (`hob.wargling`, `1ccbf823-846f-4f09-9c67-1deebb5d1d92`) — `ActiveIf` ferocious attack trigger → `+1/+0` on `This` and `Trample` on `each_you_control(creature)` until EOT.
  - **Wilderland Scrounger** (`hob.wilderland_scrounger`, `63078f42-f404-4c61-86be-45d934393b0a`) — `ActiveIf` ferocious attack trigger → `put_counters(each_you_control(creature), +1/+1, 1)`.
- **Multicolor (2):**
  - **Bard the Bowman** (`hob.bard_the_bowman`, `0b84e232-428c-424a-848c-ef95debc6e50`) — `Reach` + `TriggerCondition::Draws { who: Actor::You, nth: Some(2) }` → `TargetClause` putting a `+1/+1` counter and granting `Lifelink` until EOT.
  - **The Chief Warg** (`hob.the_chief_warg`, `c397a298-bf7f-49d7-a26a-206ccf9e8120`) — `Menace` + `ActiveIf` ferocious `TriggerCondition::attacks(you_control(creature), Per::Batch)` → `draw_cards(1)` + `lose_life(1)`.
- **Lands (6):**
  - **Elvenking's Halls** (`hob.elvenkings_halls`, `cd477096-41b1-4907-9cb3-852cb22c9ba2`), **Goblin-town** (`hob.goblin_town`, `d76df9d0-56cf-4351-a5e8-e6ae6fc791d1`), **Iron Hills** (`hob.iron_hills`, `78045c43-5cbe-48ff-837d-e7c6baac2937`), **Lake-town** (`hob.lake_town`, `2fbd0584-81a7-4c47-8af1-1c8635899a97`), **Mirkwood** (`hob.mirkwood`, `612cf954-f86c-4629-99df-4874d56fded3`) — `EntersTapped`, modal `{T}: Add {C1} or {C2}`, and sorcery `{2}{C1}{C2}, {T}, Sacrifice this`: two `+1/+1` counters on target creature you control matching `subtypes_any`.
  - **The Lonely Mountain** (`hob.the_lonely_mountain`, `b39ebc4d-a01a-4401-ab3a-bf6142c93b47`) — `subtypes: ["Mountain"]`, `EntersTappedUnless(EntryUnless::Condition(controls Equipment))` (already checks prospective `entering_controller` in `proposed_event.rs:2785`), and sorcery `{4}{R}, {T}` with `cost_reduction_per: Some(Equipment)` creating `token.dwarf_2_2_r`.

### 2. Waiting on a small shared primitive (22) — built in Slices 1–6

- **Slice 1 (7):** **Ori, Keeper of Songs** (`c5727af5-a487-4b16-8278-81c3c928c417`), **Bombur, Gentle Dreamer** (`63c317e7-432c-4817-8db4-3670a1d84be3`), **Óin the Brave** (`9984b9ef-e81c-48f4-aa33-0504171a2d3c`), **Fíli the Pathfinder** (`b02142f3-5e55-40dc-a02c-9113fb7d763c`), **Thorin Oakenshield** (`c7e18609-d1ed-4829-be11-f2ce2cfcbc49`), **Balin, Loremaster** (`42d7ca7b-c983-40fd-ad57-59f6972bb375`), **Bifur, Melodic Rider** (`ee88cc80-8fbf-451c-b2b8-09158426c26a`) — `Keyword::Storied`, `Player::enduring_story`, `Condition::HasEnduringStory`, and optional `condition` on `StaticAbility::TriggersAdditionalTime`.
- **Slice 2 (1):** **Dáin, Lord of the Iron Hills** (`99d27749-d16c-45e9-accc-6a01351c17f9`) — `StaticAbility::AttackTax` + joint combat-tax payment in `combat_actions.rs`, `payment.rs`, and `decision_group/`.
- **Slice 3 (3):** **Bolg's Company** (`ea3f5644-f7e3-40de-ada5-cea2e9113cfb`), **Smaug, Wicked Worm** (`19cc91f0-e724-41ac-b6d8-9a293bd63b42`), **Woodland Weavemaster** (`fe2b4bcf-56de-44d3-83af-aeb27f82c25e`) — chosen-sacrifice upfront cost in `mana_parts()`/`ManaUpfront`/`PaymentModel`, `SpellLki.spent: PaymentReceipt` + `Condition::SpentManaFrom(CardPredicate)`, `Effect::AddOneColorManaValue.restriction: Option<ManaRestriction>`, and CR 605.1a library-move exclusion check.
- **Slice 4 (2):** **Dwarven Mauler** (`bd0f0415-43af-4f5d-8999-853c5d42780d`), **Kíli the Resourceful** (`1805532f-6d99-47d0-9529-5f5831a7fdc8`) — `ActivatedAbilityDefinition.equip`, `PlayerTurnHistory.equip_abilities_activated`, `StaticAbility::EquipTargetingThisCostsLess(u8)`, and `StaticAbility::FirstEquipZeroCost { condition }`.
- **Slice 5 (4, includes unification):** **Elrond, Moon-Reader** (`fbcb310c-be73-46f8-8e65-8632454ccc6e`), **Great Fierce Bee** (`9d9ef88f-d208-4788-9553-cd672b3be1fe`), **The Great Goblin** (`78d8f53e-537d-4eaa-99e3-cac57fa53d22`), **Desert Were-Worm** (`fc12c22a-11ff-4fb0-bc42-dd8490b8efb7`) — `TriggerCondition::ActivatesAbility` + `GameEvent::AbilityActivated` (including mana abilities), `TriggerCondition::Dies { per }`, unified `TriggerCondition::PutsCountersOn { kind: Option<CounterKind> }` (deleting `TriggerCondition::PutsCounters`), and `AttackSize::TotalPowerAtLeast(i32)` + `TurnState::attack_batch_powers`.
- **Slice 6 (5):** **Gollum, Riddle Master** (`bbdc7e37-c65a-497a-92b7-a30a6e369c71`), **Key to the Side-Door** (`898c14a2-d897-4341-83ed-eee666df9648`), **Master's Councillors** (`addcefdd-e012-4adf-9052-e60376a8d2d3`), **The Master of Lake-town** (`3788ada6-34a9-41af-a31c-2d090550e503`), **Gleaming Splendor** (`3b087bd4-bbb7-4963-bdb6-0a700ff19a04`) — `EntryChoiceKind::OddOrEven` / `EntryChoice::Parity` / `SourceRelation::ChosenParity`, `CardPredicate.same_name_as_controlled`, `EffectValue::GraveyardsAtLeast`, and multi-target APNAP `PlayerSelector::TargetClause`.

### 3. Waiting on an authority another Task owns (0)

None. Every card in MTG-705 builds cleanly on today's engine plus Slices 1–6; no cards are marked pending in `hob.jsonl`.

---

## Shared mechanisms

### 1. Storied and the Enduring Story player designation (CR 702.195, CR 603.2d)

- **Owner:** `managym/state/src/card.rs` (`Keyword::Storied`, `StaticAbility::TriggersAdditionalTime` optional `condition`), `managym/src/state/player.rs` (`Player::enduring_story: bool`, 1 byte fitting in existing padding), `managym/state/src/ability.rs` (`Condition::HasEnduringStory`), and `managym/src/flow/sba.rs` + `managym/src/flow/zones.rs` (eager grant helper `Game::check_enduring_story()`).
- **Wire & observation shape:** `Player::enduring_story` (`skip_serializing_if = "Not::not"`), `PlayerData::enduring_story` in `observation.rs` + all six `protocol/*.schema.json` files, append-only v11 player column `player::ENDURING_STORY` (`ValueLayout::FLAG`) in `observation_layout.rs` / `observation_encoder.rs`, `Keyword::Storied` emitted as a non-evergreen keyword fact row (preserving the 14 legacy keyword columns), LLM text in `ability_description.rs` / `text_observation.rs`, and exhaustive guards in `observability.rs`.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/sba.rs` (`check_enduring_story`, lines 602–645; regressions `storied_grants_enduring_story_for_each_historic_leg_and_latches` and `storied_requires_live_storied_and_three_live_historic_permanents`, lines 6915–6994) implements CR 702.195a on `GameState.enduring_story`, marking layers dirty on transition, and separately adds `apply_city_blessing_if_triggered` (`sba.rs:653`) to handle mid-resolution Ascend checks. However, running `check_enduring_story` only inside the SBA pass misses pre-SBA legend-rule establishment and pre-ETB trigger doubling when the third historic permanent is itself a Storied Dwarf.
  - **Forge:** `forge-gui/res/cardsfolder/a/arch_of_orazca.txt` (`K:Ascend`, `Activation$ Blessing`) and `forge-game` city's blessing player flag; no HOB Storied card script found yet.
  - **XMage:** `Mage/src/main/java/mage/abilities/keyword/AscendAbility.java` models Ascend as a `SimpleStaticAbility` whose `AscendContinuousEffect` attaches `DesignationType.CITYS_BLESSING` to `Player` during continuous-effect checks; no HOB Storied implementation found yet.
- **Choice for managym:** Keep `enduring_story: bool` inline on `Player` (zero heap allocation, zero growth in `size_of::<GameState>()`), and gate `check_enduring_story()` on a cheap `!player.enduring_story` early-out plus a `StaticKinds`/layer-view check so boards without Storied pay zero scan cost. Invoke `check_enduring_story()` immediately after any battlefield entry commit (before SBAs such as the legend rule and before ETB trigger collection so Bifur's own entry sees `enduring_story == true` and triggers twice) and in `stabilize_before_priority` (covering type/supertype/control changes), bumping the `characteristics` revision only on `false -> true`. Add `#[serde(default, skip_serializing_if = "Option::is_none")] condition: Option<Condition>` to `StaticAbility::TriggersAdditionalTime` so Bifur gates Dwarf trigger doubling without a parallel static variant.
- **Affected workload:** Battlefield entry and `stabilize_before_priority` on boards with Storied permanents; zero overhead once granted or when absent. Linked stress shape: [`storied-bifur-dwarves`](#stress-shapes).
- **Directed Rust test:** `hob::storied_establishes_before_legend_rule_and_doubles_bifur_own_entry` — player controls two legendary artifacts (one matching Bifur's name in the legend-rule subcase, and a second copy of Ori in another) and casts Bifur / duplicate Ori; asserts `enduring_story` latches before the legend-rule SBA removes the duplicate, persists after all historic permanents leave, and doubles Bifur's own ETB trigger into two independently targeted `+1/+1` counter occurrences.

### 2. Attack-tax static restrictions and joint combat payment (CR 508.1d, CR 508.1h, CR 508.1i)

- **Owner:** `managym/state/src/card.rs` (`StaticAbility::AttackTax { cost: ManaCost, condition: Option<Condition> }`), `managym/src/flow/combat.rs` (`CombatState`), `managym/src/flow/combat_actions.rs` (attack affordability, `AttackObligation` override, tax settlement), `managym/src/flow/payment.rs` (`PaymentTarget::AttackTax`), and `managym/src/flow/decision_group/` (grouped attack declarations).
- **Wire & observation shape:** `StaticAbility::AttackTax` serializes into catalog tokens and `ability_description.rs` LLM text; pending attack-tax payment reuses the existing `ActionSpaceKind::PayCost` / `Decision::PayCost` surface (focusing the active player with the total owed `ManaCost`), so no new `ActionSpaceKind` or `Observation` block is added; `observability.rs` gets a `StaticAbility::AttackTax` witness bound to `hob.dain_lord_of_the_iron_hills`.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/combat.rs` (`compute_attack_tax` at line 4775, `attack_tax_is_affordable` at line 6879; regressions `attack_candidate_enumeration_does_no_combat_tax_full_scans`, `combat_tax_presence_gate_does_not_suppress_a_real_tax`, `forced_sole_tax_free_witness_survives_higher_scoring_taxed_dp_witness` at lines 12003–15481) uses a presence gate so untaxed combats skip full static scans, threads per-attacker `AttackTarget` so taxes against a player never tax attacks on planeswalkers (CR 506.2), and preserves tax-free requirement witnesses separately from taxed attacks.
  - **Forge:** `forge-game/src/main/java/forge/game/combat/CombatUtil.java` (`getAttackCost` lines 109, 280, 320; `checkPropagandaEffects` line 302) and `forge-gui/res/cardsfolder/g/ghostly_prison.txt` (`S:Mode$ CantAttackUnless | ValidCard$ Creature | Target$ You | Cost$ 2`) exempts taxed defenders from mandatory attack requirements (CR 508.1d) but pays per attacker via a synthetic `fakeSA`.
  - **XMage:** `Mage/src/main/java/mage/abilities/effects/common/combat/CantAttackYouUnlessPayAllEffect.java` (`Scope.YOU_ONLY` vs `YOU_AND_CONTROLLED_PLANESWALKERS`) and `Mage.Sets/src/mage/cards/g/GhostlyPrison.java` separate player-only taxes from planeswalker-inclusive taxes.
- **Choice for managym:** Track an `attack_tax` presence bit in `LayerBoard::static_kinds` (matching Phase's zero-scan fast path on untaxed boards). Keep sequential per-attacker declarations under `skip_trivial`: when proposing `AttackTarget::Player(defender)` for creature `id`, compute the cumulative tax for already-declared taxed attackers plus `id` and probe joint affordability through `PaymentModel` (`Obligation::Pay`), explicitly excluding `id` as a tap-mana source when `id` lacks `Keyword::Vigilance` (CR 508.1f taps non-vigilant attackers before CR 508.1h pays costs). In `attack_obligation`, a nonzero tax against a defender clears `AttacksEachCombat` compulsion for that defender (CR 508.1d), while still requiring attacks against an untaxed planeswalker if able. After the last attacker answers, if cumulative tax > 0, suspend on `PaymentTarget::AttackTax` through the single native `Payment` engine; on completion, emit `AttackersDeclared` and advance to blockers. Update `flow/decision_group/` so Academy's grouped attack draft validates the same tax optionality and affordability.
- **Affected workload:** `declare_attackers` offer generation and search forks on boards with Dáin + many attackers/lands. Linked stress shape: [`dain-attack-tax`](#stress-shapes).
- **Directed Rust test:** `hob::dain_attack_tax_overrides_must_attack_excludes_tapping_mana_dork_and_spares_planeswalker` — storied Dáin defends alongside a planeswalker against a must-attack creature and a lone Llanowar Elves; asserts the must-attack creature may decline attacking the player (or must attack the untaxed planeswalker), Llanowar Elves cannot both tap to attack and tap for `{G}` to pay Dáin's `{1}`, and two Dáins sum to `{2}` per attacker paid jointly after declaration.

### 3. Mana provenance on `SpellLki`, restricted dynamic mana, and chosen-sacrifice mana abilities (CR 106.6, CR 601.2h, CR 605.1a)

- **Owner:** `managym/state/src/stack_object.rs` (`SpellLki.spent: PaymentReceipt`), `managym/state/src/ability.rs` (`Condition::SpentManaFrom(CardPredicate)`, `Effect::AddOneColorManaValue.restriction: Option<ManaRestriction>`), `managym/state/src/card.rs` (`ActivatedAbilityDefinition::mana_parts`, `materialize_one_color_mana`), and `managym/src/flow/mana.rs` (`ManaUpfront`, `PaymentModel` `Obligation::Sacrifice`).
- **Wire & observation shape:** `SpellLki` is internal game state (not serialized in viewer `Observation`); `Condition::SpentManaFrom` and `AddOneColorManaValue.restriction` serialize into catalog tokens, `ability_description.rs`, and `observability.rs`; `ManaRestriction::only(["Elf"], ["Elf"])` already projects through `PlayerData.restricted_mana` / `pooled_mana_classes` (`observation.rs:77-83`). Chosen-sacrifice mana upfront reuses `ActionSpaceKind::SelectCard` (`ManaUpfront`), adding no new wire kind.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/types/mana.rs` (`ManaRestriction::OnlyForTypeSpellsOrAbilities`, line 324) carries subtype spend restrictions per unit; `crates/engine/src/game/mana_abilities.rs` (`handle_sacrifice_for_mana_ability`, line 2285; `deferred_spell_sacrifice_reserved`, line 2337; regressions `nested_cost_shapes_reach_the_library_predicate` at line 7885, `library_criterion_does_not_narrow_ordinary_mana_abilities` at line 8166, and `non_self_sacrifice_mana_outlet_stays_renewable` at line 9048) enforces both non-self sacrifice mana reservation and the Hobbit Update Bulletin CR 605.1a library-move exclusion.
  - **Forge:** `forge-gui/res/cardsfolder/k/kalain_reclusive_painter.txt` (`ReplacedCardLKI$CastTotalManaSpent Treasure`), `forge-gui/res/cardsfolder/s/skirk_prospector.txt` (`A:AB$ Mana | Cost$ Sac<1/Goblin>`), and `forge-gui/res/cardsfolder/s/selvala_explorer_returned.txt` (parley reveal/draw + mana).
  - **XMage:** `Mage.Sets/src/mage/cards/k/KalainReclusivePainter.java` (`ManaPaidSourceWatcher.getTreasurePaid(creature.getId(), game)` tracks mana spent per source subtype rather than sacrifice history) and `Mage.Sets/src/mage/cards/s/SkirkProspector.java` (`SimpleManaAbility` with `SacrificeTargetCost`).
- **Choice for managym:**
  1. Replace `SpellLki.spent: u16` with `SpellLki.spent: PaymentReceipt` (`Option<Arc<Paid>>`, 8 bytes inline, O(1) clone) so `Condition::SpentManaFrom(CardPredicate)` evaluates identically on both a live `SpellOnStack` and a departed `SpellLki` (CR 603.4 intervening-if recheck after counter/bounce) by checking each `SpentMana.source`'s live permanent or `ObjectLki` against the predicate.
  2. Add `#[serde(default, skip_serializing_if = "Option::is_none")] restriction: Option<ManaRestriction>` to `Effect::AddOneColorManaValue` and pass it into `materialize_one_color_mana`, keeping Elf mana on the single `ManaRestriction` authority while `layers.rs`/`mana.rs` dynamically read `ObjectSelector::This.property(Power, Sum)`.
  3. Permit `self.sacrifice()` in `ActivatedAbilityDefinition::mana_parts()` when `finite` holds (tapping source, sacrificing source, or sacrificing another permanent), extending `ManaUpfront` and `PaymentModel` with `Obligation::Sacrifice` parallel to `Obligation::Tap` (and marking the payment model `coupled` when a sacrifice candidate is also a mana source or cost-affecting permanent so joint reservation never double-spends a Goblin). Explicitly guard and test CR 605.1a (Hobbit Update Bulletin): any activation whose cost or effect moves cards to or from a library returns `None` from `mana_parts()` and uses the stack.
- **Affected workload:** `PaymentModel` search on boards with Bolg's Company + multiple Goblins / mana creatures, and dynamic power mana evaluation on Woodland Weavemaster. Linked stress shape: [`bolgs-company-goblin-payment`](#stress-shapes).
- **Directed Rust tests:**
  - `hob::smaug_wicked_worm_reads_actual_treasure_mana_not_sacrifice_history` — floating Treasure mana spent on spell A triggers Smaug (even if spell A is countered before the trigger resolves), while sacrificing a Treasure to Bargain/Stir Up Trouble and paying with Forests does not.
  - `hob::bolgs_company_mana_ability_reserves_goblin_jointly_and_library_mover_uses_stack` — Bolg's Company activates as a CR 605.1a mana ability during spell payment without allowing the same Goblin to pay both Bolg's Company and Stir Up Trouble; a constructed draw+mana fixture proves CR 605.1a puts library-moving mana effects on the stack.

### 4. Equip ability identity, target-dependent equip reduction, and first-equip `{0}` alternative cost (CR 702.6a, CR 118.9, CR 601.2f, CR 602.2b)

- **Owner:** `managym/state/src/card.rs` (`ActivatedAbilityDefinition.equip: bool`, `StaticAbility::EquipTargetingThisCostsLess(u8)`, `StaticAbility::FirstEquipZeroCost { condition: Option<Condition> }`), `managym/src/flow/turn.rs` (`PlayerTurnHistory.equip_abilities_activated: u32`), and `managym/src/flow/play.rs` (`activate_ability_action`, `activated_ability_targets`, `prepare_activated_ability`).
- **Wire & observation shape:** `PlayerTurnHistory.equip_abilities_activated` (`skip_serializing_if = "is_zero"`) added to `PlayerTurnHistory`, all six `protocol/*.schema.json` files, and append-only v11 turn-state column `turn_state::EQUIP_ABILITIES_ACTIVATED` (`ValueLayout::COUNT`) in `observation_layout.rs` / `observation_encoder.rs`. `ActivatedAbilityDefinition.equip` omits when `false` (`skip_serializing_if = "Not::not"`). Optional `{0}` equip reuses the existing activation cost-branch choice (`Decision::ChooseAlternative` / `CostComponent::AnyOf`) so the player explicitly chooses between normal cost and `{0}` whenever both are payable, and skips trivially only when only one branch is legal.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/casting.rs` (`runtime_granted_equip_abilities`, lines 465–510) distinguishes CR 702.6a equip abilities from arbitrary attach abilities; no first-equip-free card precedent found in downloaded `casting_costs.rs`.
  - **Forge:** `forge-gui/res/cardsfolder/b/bruenor_battlehammer.txt` (`S:Mode$ AlternativeCost | ValidSA$ Activated.Equip | ValidPlayer$ You | Cost$ 0 | CheckSVar$ X | SVarCompare$ LT1` with `SVar:X:Count$ThisTurnActivated_Activated.Equip+YouCtrl`) and `forge-gui/res/cardsfolder/f/fervent_champion.txt` (`S:Mode$ ReduceCost | ValidTarget$ Card.Self | ValidSpell$ Activated.Equip | Activator$ You | Amount$ 3`).
  - **XMage:** `Mage.Sets/src/mage/cards/b/BruenorBattlehammer.java` (`BruenorBattlehammerCostEffect` clears *both* mana and non-mana costs when the player accepts `{0}`, tracked per turn by `BruenorBattlehammerWatcher`; regression `Mage.Tests/src/test/java/org/mage/test/cards/single/afr/BruenorBattlehammerTest.java` tests both ordinary mana equip and non-mana `Demonmail Hauberk`) and `Mage.Sets/src/mage/cards/f/FerventChampion.java` (`ReduceCostEquipTargetSourceEffect`).
- **Choice for managym:** Mark CR 702.6a equip abilities directly with `equip: bool` set by `ActivatedAbilityDefinition::equip()` (and on the handful of manual equip literals like `hob.glamdring_foe_hammer` and `hob.my_precious`), leaving non-equip attach abilities untouched. Increment `PlayerTurnHistory.equip_abilities_activated` whenever a player activates an equip ability regardless of whether Kíli was on the battlefield or whether `{0}` was chosen (so a second equip never gets `{0}`). For `FirstEquipZeroCost`, offer a `CostComponent::AnyOf` alternative replacing the *entire* equip cost (including My Precious's `{2}, Pay 2 life`) with `{0}` when `equip_abilities_activated == 0` and `condition` holds. For `EquipTargetingThisCostsLess(n)`, mirror `CostsLessIfTargets` (`play.rs:883`): pre-target legality checks affordability against the cheapest legal target, and once the target is locked, reduces generic mana by `n` (floor 0, preserving colored and life costs) only if the chosen target has the static.
- **Affected workload:** Equipment activation offer generation and target pricing with multiple Equipment and creatures. Linked stress shape: [`kili-mauler-equip-pricing`](#stress-shapes).
- **Directed Rust test:** `hob::kili_zero_equip_replaces_life_cost_once_and_mauler_reduces_only_when_targeted` — storied Kíli activates My Precious (`{2}, Pay 2 life`) for `{0}` without losing life, then a second equip in the same turn pays full cost minus Dwarven Mauler's `{2}` only when targeting Dwarven Mauler (never another creature, and preserving colored/life costs).

### 5. Event-history triggers & counter-trigger unification (CR 602.2, CR 603.2, CR 603.3, CR 603.10a, CR 605.3b)

- **Owner:** `managym/state/src/ability.rs` (`TriggerCondition::ActivatesAbility { who, source }`, `TriggerCondition::Dies { subject, per }`, unified `TriggerCondition::PutsCountersOn { who, kind: Option<CounterKind>, subject }`, `AttackSize::TotalPowerAtLeast(i32)`), `managym/src/flow/event.rs` (`GameEvent::AbilityActivated`), `managym/src/flow/turn.rs` (`TurnState.attack_batch_powers: Option<Box<[Vec<i32>; 2]>>`), `managym/src/flow/triggers.rs`, `managym/src/flow/zones.rs`, `managym/src/flow/mana.rs`, and `managym/src/cards/token_renames.rs`.
- **Wire & observation shape:** `TriggerCondition::Dies.per` omits `Per::Object` (`skip_serializing_if = "Per::is_object"`), preserving every existing card digest and pinned pilot. Unifying `TriggerCondition::PutsCounters` into `TriggerCondition::PutsCountersOn` (with `kind: Option<CounterKind>`, migrating the two callers in `fra.rs` and `tla.rs`) retires `TriggerCondition::PutsCounters` and classifies it in `token_renames.rs` (zero drift on `test_pinned_pilot.py`). `TurnState.attack_batch_powers` is boxed (`Option<Box<...>>`, 8 bytes inline, 0 heap allocation on turns without attacks); expose `max_attack_batch_power` as an append-only v11 turn-state column (`turn_state::MAX_ATTACK_BATCH_POWER`) and `PlayerTurnHistory` field + `protocol/*.schema.json` update so policies observe whether Desert Were-Worm's first-12-power threshold has already been spent this turn.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/trigger_matchers.rs` (`match_ability_activated`, line 6534, explicitly matching both stack activations and mana abilities via `departed_source_lki` and guarding against double-collection via `trigger_state.is_pending()`), `crates/engine/src/game/triggers.rs` (`matching_batched_trigger_events` at line 1641, `matching_counter_added_events_by_recipient` at line 1764).
  - **Forge:** `forge-game/src/main/java/forge/game/trigger/TriggerChangesZoneAll.java` (batch dies looking back in time via `table.getLastStateBattlefield()`), `forge-game/src/main/java/forge/game/trigger/TriggerCounterAddedOnce.java` (one occurrence per permanent per counter-placement event), and `forge-gui/res/cardsfolder/k/karlach_fury_of_avernus.txt` (`FirstCombat$ True` vs qualifying-batch tracking).
  - **XMage:** `Mage/src/main/java/mage/abilities/common/ActivateAbilityTriggeredAbility.java` (line 45: `// mana abilities have no stack object (605.3b)`), `Mage/src/main/java/mage/abilities/common/OneOrMoreCountersAddedTriggeredAbility.java`, and `Mage.Sets/src/mage/cards/k/KarlachFuryOfAvernus.java`.
- **Choice for managym:**
  1. Emit `GameEvent::AbilityActivated { player, source_object }` at both stack activation commit (`play.rs`) and mana-ability activation commit (`mana.rs`, covering simple mana taps during payment and `ManaUpfront` activations); `TriggerCondition::ActivatesAbility` indexes under its own `EventKind::AbilityActivated`, matching live or departed `ObjectLki` (so sacrificing Bolg's Company or a creature-Treasure still triggers Elrond, and mana-ability triggers wait until next priority per CR 603.3). Keep `ActivatesLoyaltyAbility` intact for `min_counters_removed` and zero pilot drift.
  2. Add `per: Per` to `TriggerCondition::Dies` and check simultaneous death batches in `triggers.rs` (mirroring `Discards { per: Per::Batch }`) using pre-departure battlefield LKI so a board wipe killing Great Fierce Bee + 3 other creatures triggers Great Fierce Bee once.
  3. Delete `TriggerCondition::PutsCounters` and widen `TriggerCondition::PutsCountersOn.kind` to `Option<CounterKind>` (`None` = any counter kind), emitting one occurrence per permanent per placement so a Goblin Orc Army triggers The Great Goblin once, not thrice.
  4. Add `AttackSize::TotalPowerAtLeast(i32)` and record each committed `AttackersDeclared` batch's summed power in `TurnState.attack_batch_powers` so `Attacks { per: Per::Batch, attackers: TotalPowerAtLeast(12), nth: Some(1) }` tracks the player's first qualifying 12+ power attack globally across the turn (including when Desert Were-Worm enters or blinks between combats).
- **Affected workload:** `TriggerIndex` dispatch during mana payment (when Elrond is on board) and simultaneous death batches (board wipes with Great Fierce Bee). Linked stress shape: [`elrond-mana-triggers-and-bee-wipe`](#stress-shapes).
- **Directed Rust tests:**
  - `hob::elrond_triggers_once_on_creature_mana_ability_and_blinks_two_other_nonlands` — tapping Llanowar Elves for mana while paying a spell triggers Elrond once (waiting until priority) and a second creature activation does not re-trigger; Elrond's `{5}{U}{U}` returns exiled cards under owners' control at end step while exiled tokens do not return.
  - `hob::great_fierce_bee_triggers_once_on_simultaneous_wrath_including_self` — board wipe destroying Bee + 3 other creatures yields exactly one scry-1 trigger.
  - `hob::great_goblin_counts_any_counter_once_on_overlapping_subtypes` — putting counters on a Goblin Orc Army triggers The Great Goblin once per placement event; death trigger grants impulse play through end of next turn.
  - `hob::desert_were_worm_triggers_on_first_12_power_attack_only` — combat 1 with total power 8 does not trigger; combat 2 with power 12 triggers untap + extra combat (no extra main phase); blinking Were-Worm does not re-enable a second trigger on combat 3.

### 6. Entry parity choice, controlled-name discard, threshold graveyard count, and multi-target APNAP player selector (CR 614.12a, CR 107.1b, CR 201.2a, CR 121.2c)

- **Owner:** `managym/state/src/permanent.rs` (`Parity`, `EntryChoice::Parity(Parity)`), `managym/state/src/card.rs` (`EntryChoiceKind::OddOrEven`), `managym/state/src/predicate.rs` (`SourceRelation::ChosenParity`, `CardPredicate.same_name_as_controlled: Option<Box<CardPredicate>>`), `managym/state/src/ability.rs` (`EffectValue::GraveyardsAtLeast { who, min }`), and `managym/src/flow/resolution.rs` (`players_for_selector` for `PlayerSelector::TargetClause`).
- **Wire & observation shape:** `EntryChoice::Parity` serializes as `"even"`/`"odd"` in `PermanentData.chosen`, projecting as a permanent fact row (`record_vocabulary.rs`), LLM text (`ability_description.rs`), and `observability.rs`; `ChooseEntryValue` offers 2 actions (`Odd`, `Even`). `CardPredicate.same_name_as_controlled` omits when `None`. `EffectValue::GraveyardsAtLeast` sets `self.state.graveyard.any = true` in `layers.rs` so graveyard moves invalidate Master's Councillors' cached P/T. `PlayerSelector::TargetClause` changes no wire schema.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/layers.rs` and `triggers.rs` handle entry-chosen permanent state and exhausted modal triggers; no dedicated `EntryChoice::Parity` enum found in the inspected slice (parity is expressed via `even_mana_value` / property filters).
  - **Forge:** `forge-gui/res/cardsfolder/v/void_winnower.txt` (`Card.cmcEven`, 0 is even) and `forge-gui/res/cardsfolder/g/gyruda_doom_of_depths.txt` (even mana value check); `TriggerChangesZone` / `Count$Valid` for graveyard threshold counts.
  - **XMage:** `Mage.Sets/src/mage/cards/v/VoidWinnower.java` / `GyrudaDoomOfDepths.java` check `manaValue % 2 == 0` (0 is even); `Mode` tracking uses `alreadyChosen` per permanent incarnation.
- **Choice for managym:**
  1. Add `Parity { Even, Odd }` to `EntryChoice` and `EntryChoiceKind::OddOrEven` + `SourceRelation::ChosenParity` (reading `spell.mana_value` including announced X on the stack, CR 202.3e, with 0 even per CR 107.1b). Reuse existing `Modes { unchosen: true, .. }` + `Modification::ModeChosen` for Gollum, verifying that when all 3 modes are spent on an incarnation, a 4th matching spell removes the trigger cleanly without removing Gollum, while a bounced/re-entered Gollum gets a fresh parity choice and fresh mode set (CR 400.7).
  2. Add `same_name_as_controlled: Option<Box<CardPredicate>>` to `CardPredicate` (evaluated in `payment.rs::DiscardMatching` against the activating player's effective battlefield characteristics, rejecting empty names per CR 201.2a and respecting clones/`Nonlegendary`).
  3. Add `EffectValue::GraveyardsAtLeast { who: PlayerSelector, min: u8 }` so both `Master's Councillors` (layer 7c static P/T) and `The Master of Lake-town` (death draw) share one value read with precise graveyard cache invalidation.
  4. Update `players_for_selector` (`resolution.rs:1698`) so `PlayerSelector::TargetClause(index)` yields every legal player target of that clause in APNAP order (CR 121.2c), unlocking Gleaming Splendor's two-target draw (and CR 608.2b partial-illegality when one target gains hexproof) with zero new variants.
- **Affected workload:** `DiscardMatching` legality check for Key to the Side-Door (scans controller's battlefield once per activation check, linear in controlled permanents) and graveyard-triggered layer invalidation for Master's Councillors. Linked stress shape: [`gollum-modes-and-key-legendaries`](#stress-shapes).
- **Directed Rust tests:**
  - `hob::gollum_parity_remembers_modes_handles_x_and_exhaustion_and_resets_on_blink` — choosing Even matches MV 0 and `{X}{R}` with X=1 (MV 2), remembers each used mode across turns, removes the 4th trigger cleanly without harming Gollum, and resets on flicker.
  - `hob::key_to_the_side_door_requires_live_legendary_namesake_and_respects_nonlegendary` — legal only when hand holds a legendary card sharing an effective name with a currently controlled legendary permanent (rejects empty names and copies made nonlegendary).
  - `hob::masters_councillors_and_master_of_laketown_count_both_threshold_graveyards` — +0/+2/+4 power as 0/1/2 graveyards reach 7 cards; Master of Lake-town mills on damage and life-payment loss and draws 0/1/2 on death.
  - `hob::gleaming_splendor_draws_two_target_players_in_apnap_and_handles_hexproof` — draws active player first; if one player gains hexproof in response, only the remaining legal target draws.

---

## Stress shapes

Boards to measure in `card-perf` via `bench_states` at sizes `4, 8, 16`:

1. **`storied-bifur-dwarves`**: `Bifur, Melodic Rider` + `Fíli the Pathfinder` + `Thorin Oakenshield` + N legendary Dwarves/Equipment entering and triggering ETB/ward; checkpoint at ETB trigger placement & layer rebuild; grows N Dwarf trigger sources and N artifact/creature ward grants (caches: `LayerBoard`, `TriggerIndex`; work should scale O(N) per entry, O(1) `enduring_story` read after latch).
2. **`dain-attack-tax`**: `Dáin, Lord of the Iron Hills` (storied) defending against N attacking creatures + N untapped lands/mana creatures; checkpoint at `DeclareAttackers` offer enumeration and joint tax payment; grows N attackers and N mana sources (caches: `LayerBoard.static_kinds.attack_tax`, `PaymentModel` equivalence classes; watch for superlinear attack-tax probing across N attackers).
3. **`bolgs-company-goblin-payment`**: `Bolg's Company` + `Woodland Weavemaster` + N Goblins/Elves + `Stir Up Trouble` in hand; checkpoint at priority cast legality and `ManaUpfront` sacrifice choice; grows N Goblin sacrifice candidates and N Elf power pumps (caches: `PaymentModel` coupled search and dynamic mana finalization; watch for combinatorial sacrifice-vs-payment explosion).
4. **`kili-mauler-equip-pricing`**: `Kíli the Resourceful` (storied) + `Dwarven Mauler` + N Equipment + N creatures; checkpoint at priority activation enumeration and equip target selection; grows N Equipment × N creature targets (caches: `LayerBoard` activation finalization; pre-target affordability must not re-run full payment search per target).
5. **`elrond-mana-triggers-and-bee-wipe`**: `Elrond, Moon-Reader` + `Great Fierce Bee` + `The Great Goblin` + N creature mana dorks and Goblin/Orc/Army tokens; checkpoint at casting a spell paid by tapping N mana creatures and resolving a board wipe over N creatures; grows N mana activations and N simultaneous deaths (caches: `TriggerIndex` keyed by `EventKind::AbilityActivated` and batch `Dies`; work must stay linear in N).
6. **`gollum-modes-and-key-legendaries`**: `Gollum, Riddle Master` + `Key to the Side-Door` + `Master's Councillors` + N distinct legendary permanents on board and N cards in hand/graveyards; checkpoint at Key activation legality and opponent spell-cast trigger placement; grows N controlled legendaries × hand size and graveyard size (caches: `LayerBoard` graveyard invalidation; Key legality check must stay linear in board + hand).

---

## Slices (in build order, riskiest primitive first)

### Slice 1 — Storied & Enduring Story + conditional trigger doubler (7 cards)

- **Scope:**
  - Engine/state: `Keyword::Storied`, `Player::enduring_story`, `Condition::HasEnduringStory`, `Game::check_enduring_story()` (on battlefield entry before SBAs/ETB triggers and in `stabilize_before_priority`), `StaticAbility::TriggersAdditionalTime` optional `condition`, `PlayerData.enduring_story`, v11 `player::ENDURING_STORY`, `protocol/*.schema.json`, `ability_description.rs`, `observability.rs`.
  - Token: `token.dwarf_2_2_r` in `managym/cards/src/tokens.rs`.
  - Cards (7): **Ori, Keeper of Songs**, **Bombur, Gentle Dreamer**, **Óin the Brave**, **Fíli the Pathfinder**, **Thorin Oakenshield**, **Balin, Loremaster**, **Bifur, Melodic Rider**.
- **Obsolete symbols deleted:** None (pure addition; `TriggersAdditionalTime` gains an optional defaulted field).
- **Surfaces changed:** Native state/flow, `Observation` JSON, v11 `player` column (append-only), all 6 `protocol/*.schema.json` files, LLM text, learning tokens (`Keyword::Storied`, `Condition::HasEnduringStory`), `observability.rs`.
- **Interactions verified:** Storied establishes before legend-rule SBA and latches permanently; Bifur entering as the 3rd historic permanent doubles its own ETB trigger; Thorin grants ward `{1}` once to an artifact creature (no double ward); Balin discards 0 or N cards, draws X, and deals X from departed LKI if removed before resolution; Fíli's nontoken Dwarf trigger does not recurse on its own 2/2 red Dwarf tokens; Bombur untaps only once storied.
- **Checks:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test catalog --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-engine --test rules_tests storied`
  - `CARGO_BUILD_JOBS=2 cargo test --test protocol_schema_tests`

### Slice 2 — Attack-tax static restriction & joint combat payment (1 card)

- **Scope:**
  - Engine/state: `StaticAbility::AttackTax { cost, condition }`, `LayerBoard.static_kinds.attack_tax`, sequential attacker affordability probe in `combat_actions.rs` (excluding non-vigilant attacker from paying its own tax), CR 508.1d `AttackObligation` optionality override, `PaymentTarget::AttackTax` settlement in `payment.rs`/`tick.rs`, grouped attack declaration parity in `flow/decision_group/`, `ability_description.rs`, `observability.rs`.
  - Card (1): **Dáin, Lord of the Iron Hills**.
- **Obsolete symbols deleted:** None (pure addition).
- **Surfaces changed:** Native state/flow, `decision_group` grouped combat API, LLM text, learning tokens, `observability.rs` (reuses `ActionSpaceKind::PayCost`; no frozen observation/schema break).
- **Interactions verified:** Dáin dormant until storied; when storied, taxes attacks against defender player (`{1}` per attacker, summing across multiple Dáins) but NOT planeswalkers; overrides `AttacksEachCombat` when attacking player requires paying tax; excludes tapping non-vigilant mana dork to pay its own tax while allowing a vigilant mana dork to do so; replay/fork mid-tax-payment reproduces exact offers and outcomes.
- **Checks:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-engine --test rules_tests attack_tax`
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib decision_group`

### Slice 3 — Mana provenance on `SpellLki`, restricted dynamic mana & chosen-sacrifice mana abilities (3 cards)

- **Scope:**
  - Engine/state: replace `SpellLki.spent: u16` with `PaymentReceipt`, `Condition::SpentManaFrom(CardPredicate)`, `Effect::AddOneColorManaValue.restriction: Option<ManaRestriction>`, chosen-sacrifice upfront cost in `mana_parts()` / `ManaUpfront` / `PaymentModel` (`Obligation::Sacrifice` + coupled check), CR 605.1a library-move exclusion guard, `ability_description.rs`, `observability.rs`.
  - Cards (3): **Bolg's Company**, **Smaug, Wicked Worm**, **Woodland Weavemaster**.
- **Obsolete symbols deleted:** `SpellLki.spent: u16` scalar field (replaced in-place by `SpellLki.spent: PaymentReceipt`, keeping `SpellLki::spent_total()` / `spent.total()`).
- **Surfaces changed:** Native state/flow, LLM text, learning tokens, `observability.rs`.
- **Interactions verified:** Bolg's Company taps+sacrifices another Goblin as a CR 605.1a mana ability during payment with joint Goblin reservation and live other-Goblin haste; library-moving mana activation stays on the stack (CR 605.1a); Woodland Weavemaster produces power-scaled single-color mana restricted strictly to Elf spells and Elf-source activations (reacting to temporary +1/+1 Elf ETB pumps); Smaug creates tapped Treasures per opponent artifact and triggers on actual Treasure-origin mana spent (surviving counterspell via `SpellLki`, ignoring non-mana Treasure sacrifices).
- **Checks:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib mana::`
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-engine --test rules_tests mana_provenance`

### Slice 4 — Equip ability identity, target-dependent equip reduction & first-equip `{0}` alternative cost (2 cards)

- **Scope:**
  - Engine/state: `ActivatedAbilityDefinition.equip: bool` (set in `ActivatedAbilityDefinition::equip()` and audited on existing manual equip literals in `cards/src/`), `PlayerTurnHistory.equip_abilities_activated`, v11 `turn_state::EQUIP_ABILITIES_ACTIVATED`, `protocol/*.schema.json`, `StaticAbility::EquipTargetingThisCostsLess(u8)`, `StaticAbility::FirstEquipZeroCost { condition }`, target-dependent equip pricing and optional `{0}` cost branch in `play.rs`/`payment.rs`, `ability_description.rs`, `observability.rs`.
  - Cards (2): **Dwarven Mauler**, **Kíli the Resourceful**.
- **Obsolete symbols deleted:** None (pure addition).
- **Surfaces changed:** Native state/flow, `Observation` JSON (`PlayerTurnHistory`), v11 `player_turn_state` column (append-only), all 6 `protocol/*.schema.json` files, LLM text, learning tokens, `observability.rs`.
- **Interactions verified:** Kíli's `{0}` alternative cost requires enduring story, applies only to the player's first equip activation of the turn (even if Kíli entered after an earlier equip or the player declined `{0}`), replaces both mana and life costs (`My Precious`), and never affects non-equip attach abilities; Kíli's Dwarf/Equipment ETB draw triggers at most once each turn; Dwarven Mauler reduces equip generic cost by `{2}` (floor 0, preserving colored/life costs) only when targeted.
- **Checks:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test fdn --test eld --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test --test protocol_schema_tests`

### Slice 5 — Event-history triggers & `PutsCounters` unification (4 cards)

- **Scope:**
  - Engine/state: `GameEvent::AbilityActivated` + `TriggerCondition::ActivatesAbility { who, source }` (fired from both `play.rs` and `mana.rs`), `TriggerCondition::Dies { subject, per }` with batch-death matching in `zones.rs`/`triggers.rs`, **unification** of `TriggerCondition::PutsCounters` into `TriggerCondition::PutsCountersOn { who, kind: Option<CounterKind>, subject }` (migrating callers in `fra.rs` and `tla.rs`, classifying retired `TriggerCondition::PutsCounters` in `token_renames.rs`), `AttackSize::TotalPowerAtLeast(i32)` + `TurnState.attack_batch_powers` + `PlayerTurnHistory.max_attack_batch_power` + v11 `turn_state::MAX_ATTACK_BATCH_POWER` + `protocol/*.schema.json`, `ability_description.rs`, `observability.rs`.
  - Cards (4): **Elrond, Moon-Reader**, **Great Fierce Bee**, **The Great Goblin**, **Desert Were-Worm**.
- **Obsolete symbols deleted:** `TriggerCondition::PutsCounters` (deleted from `managym/state/src/ability.rs` and all match sites; token retired in `managym/src/cards/token_renames.rs`).
- **Surfaces changed:** Native state/flow, `Observation` JSON (`PlayerTurnHistory`), v11 `player_turn_state` column (append-only), all 6 `protocol/*.schema.json` files, LLM text, learning tokens + `token_renames.rs`, `observability.rs`.
- **Interactions verified:** Elrond triggers once per turn on creature activations including mana abilities (waiting until next priority) and delayed-blinks up to two other nonlands under owners' control; Great Fierce Bee triggers once on simultaneous multi-creature wrath including itself; The Great Goblin triggers once per qualifying Goblin/Orc/Army counter placement (any counter kind, no double-count on overlapping subtypes) and exiles top card playable through end of next turn on death; Desert Were-Worm's live Mountain power triggers untap + extra combat (no extra main phase) only on the player's first 12+ power attack each turn.
- **Checks:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test fra --test tla --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test --test protocol_schema_tests`

### Slice 6 — Entry parity, controlled-name discard, threshold graveyard count & multi-target APNAP player selector (5 cards)

- **Scope:**
  - Engine/state: `Parity` / `EntryChoice::Parity` / `EntryChoiceKind::OddOrEven` / `SourceRelation::ChosenParity`, `CardPredicate.same_name_as_controlled: Option<Box<CardPredicate>>` (evaluated in `payment.rs` against live battlefield characteristics), `EffectValue::GraveyardsAtLeast { who, min }` (with `layers.rs` graveyard invalidation), multi-target APNAP `PlayerSelector::TargetClause` in `resolution.rs`, `record_vocabulary.rs`, `ability_description.rs`, `observability.rs`.
  - Cards (5): **Gollum, Riddle Master**, **Key to the Side-Door**, **Master's Councillors**, **The Master of Lake-town**, **Gleaming Splendor**.
- **Obsolete symbols deleted:** None (pure addition).
- **Surfaces changed:** Native state/flow, `Observation` JSON (`PermanentData.chosen`), v11 fact rows (`record_vocabulary.rs`), LLM text, learning tokens, `observability.rs`.
- **Interactions verified:** Gollum chooses Odd/Even on entry (0 is even, X spells include X on stack), remembers used modes per incarnation across turns, drops the 4th trigger cleanly when modes are exhausted without removing Gollum, and resets on flicker; Key to the Side-Door grants unblockable and gates its draw-2 activation on a legendary hand card sharing an effective name with a controlled legendary permanent; Master's Councillors and The Master of Lake-town both read 0/1/2 threshold graveyards accurately (and Master of Lake-town mills on combat, noncombat, and life-payment loss); Gleaming Splendor makes Treasure on opponent's 2nd draw and draws two target players in APNAP order (respecting single-target hexproof).
- **Checks:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test catalog --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-engine --test rules_tests parity`

### Slice 7 — Composing 26-card HOB 3 tail + final refresh & handoff checks

- **Scope:**
  - Token: `token.bear_2_2_g` in `managym/cards/src/tokens.rs`.
  - Cards (26): **Belladonna Took**, **Lake-town Toymaker**, **Magnificent End**, **The Queen of Dale**, **Lakeshore Apothecary**, **The Lord of the Eagles**, **Uncover the Moon-Letters**, **Desolation Prowler**, **Dreaded Bat-Cloud**, **Nighthowl Pursuer**, **Ravening Warg**, **Stir Up Trouble**, **Desolation of Smaug**, **Smaug the Magnificent**, **Dancing from Dark to Dawn**, **Nasty Little Rabbit**, **Wargling**, **Wilderland Scrounger**, **Bard the Bowman**, **The Chief Warg**, **Elvenking's Halls**, **Goblin-town**, **Iron Hills**, **Lake-town**, **The Lonely Mountain**, **Mirkwood**.
  - Fixtures & ledger: append all 48 HOB cards to `managym/tests/fixtures/scryfall_cards.json`, update `hob.jsonl` `implementation` entries for all 48 cards, rebuild and atomically install the native extension, run `uv run --extra dev python scripts/refresh_academy_fixtures.py`, update `scratch/tour.yaml`, and add `bench_states` recipes in `managym/examples/bench_states/hob.rs` for the new stress shapes if needed before `card-perf`.
- **Obsolete symbols deleted:** None (pure addition).
- **Surfaces changed:** `managym/cards/src/hob.rs`, `managym/cards/src/tokens.rs`, `managym/cards/tests/cards/hob.rs`, `managym/tests/fixtures/scryfall_cards.json`, Academy fixtures, `.lf/wave/coverage/research/standard-2026-11/sets/hob.jsonl`.
- **Interactions verified:**
  - Belladonna Took counts resolutions (countered trigger does not advance to mode 2).
  - The Queen of Dale tracks opponent's first noncreature spell globally and keeps recruit's discarded nonland check across Necrodominance exile replacement.
  - Bard the Bowman waits until a recruit's discard finishes before choosing targets for its 2nd-draw trigger.
  - Uncover the Moon-Letters reads actual mana spent (distinguishing Lord of the Eagles reduction, delve/free casts, and X = 0 skipping discard).
  - Ferocious `ActiveIf` (Nighthowl Pursuer, Ravening Warg, Wargling, Wilderland Scrounger, Chief Warg) still resolves if the 4-power creature leaves after attack declaration, whereas Nasty Little Rabbit's `intervening_if` fails to resolve if the 4-power creature leaves.
  - Stir Up Trouble reserves sacrifice vs `{4}` jointly; Desolation of Smaug's 4-color Dragon mana rejects non-Dragon spells and activations; The Lonely Mountain checks prospective entering controller's Equipment count and reduces its Dwarf activation by Equipment count.
- **Checks & card-batch handoff checks:**
  ```sh
  # Card roots & exhaustive witness (from managym/)
  CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test catalog --test observability
  CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-cards --test observability -E 'test(observability::every_effect_variant_reaches_the_learning_tokens)'
  # Card-batch handoff checks (from managym/)
  cargo test --test conformance_tests
  cargo test -p managym-cards --test catalog scryfall::
  cargo test -p managym-engine --lib state_edit
  # Rebuild + atomic install of native extension, then from repo root:
  uv run --extra dev python scripts/refresh_academy_fixtures.py
  uv run --no-project python scripts/card_tests.py
  uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q
  uv run --extra dev pytest tests/model/test_input_scales.py -q
  uv run --extra dev pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py tests/model/test_record_coverage.py -q
  uv run --extra dev pytest tests/env/test_named_observation_layout.py tests/env/test_observation.py -q
  ```

---

## Author synergies and cross-card interaction checks

1. **Storied Dwarf shell (`Fíli` + `Bifur` + `Balin` + `Thorin` + `Kíli` + `Dáin` + `The Lonely Mountain`):** Casting Bifur as the 3rd historic permanent establishes enduring story immediately, doubling Bifur's own ETB trigger and Fíli's Dwarf creation; Thorin grants ward `{1}` once to Equipment creatures; Kíli equips `My Precious` or `Glamdring` for `{0}` once per turn while `Dwarven Mauler` discounts a second equip targeting itself.
2. **Draw-two & recruit shell (`The Queen of Dale` + `Bard the Bowman` + `Lakeshore Apothecary` + `Master's Councillors` + `Gleaming Splendor` + `Lake-town Toymaker`):** Opponent casting a noncreature spell triggers Queen of Dale's recruit draw (counting as draw #2 if you already drew once), triggering Bard, Apothecary, and Councillors after recruit finishes; Gleaming Splendor's two-player draw triggers your 2nd-draw payoffs and opponent's 2nd-draw Treasure simultaneously.
3. **Treasure & Dragon shell (`Smaug the Magnificent` + `Smaug, Wicked Worm` + `Desolation of Smaug` + `Uncover the Moon-Letters`):** Smaug, Wicked Worm creates tapped Treasures; cracking a Treasure to cast a noncreature spell triggers both Wicked Worm (Treasure-origin mana) and Uncover the Moon-Letters (actual mana spent); Desolation of Smaug clears non-Dragons and floats 4 Dragon-only mana to cast Smaug the Magnificent.
4. **Goblin/Elf mana & activation shell (`Bolg's Company` + `The Great Goblin` + `Woodland Weavemaster` + `Elrond, Moon-Reader` + `Stir Up Trouble`):** Activating Bolg's Company or Woodland Weavemaster during spell payment triggers Elrond once (queued until priority) while reserving sacrificed Goblins jointly against Stir Up Trouble; putting counters on a Goblin Orc Army triggers The Great Goblin once.
5. **Ferocious & extra-combat shell (`Desert Were-Worm` + `The Chief Warg` + `Nighthowl Pursuer` + `Wargling` + `Wilderland Scrounger` + `Nasty Little Rabbit`):** Removing the lone 4-power creature in response to triggers splits `ActiveIf` attacks (still resolve) from Nasty Little Rabbit's `intervening_if` (fizzles); Desert Were-Worm's Mountain bonus pushes total declared power to 12 for an extra combat without an extra main phase.
6. **Mill & graveyard-threshold shell (`The Master of Lake-town` + `Master's Councillors` + `Dreaded Bat-Cloud` + `Great Fierce Bee`):** Damage and `Desolation Prowler`'s 2-life payment both trigger Master of Lake-town's mill, filling graveyards to 7+ for Master's Councillors' `+2/+0` per qualifying graveyard and Master of Lake-town's death draw.
