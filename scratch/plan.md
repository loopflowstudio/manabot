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
- **Slice 5 (4, includes unification):** **Elrond, Moon-Reader** (`fbcb310c-be73-46f8-8e65-8632454ccc6e`), **Great Fierce Bee** (`9d9ef88f-d208-4788-9553-cd672b3be1fe`), **The Great Goblin** (`78d8f53e-537d-4eaa-99e3-cac57fa53d22`), **Desert Were-Worm** (`fc12c22a-11ff-4fb0-bc42-dd8490b8efb7`) — `TriggerCondition::ActivatesAbility` + `GameEvent::AbilityActivated` (including mana abilities), `TriggerCondition::Dies { per }`, unified `TriggerCondition::PutsCountersOn { kind: Option<CounterKind> }` (deleting `TriggerCondition::PutsCounters`), and `AttackSize::TotalPowerAtLeast(u32)` + stamped `AttackersDeclared` power.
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

- **Owner:** `managym/state/src/ability.rs` (`TriggerCondition::ActivatesAbility { who, source }`, `TriggerCondition::Dies { subject, per }`, unified `TriggerCondition::PutsCountersOn { who, kind: Option<CounterKind>, subject }`, `AttackSize::TotalPowerAtLeast(i32)`), `managym/src/flow/event.rs` (`GameEvent::AbilityActivated`), `managym/src/flow/turn.rs` (`AttackersDeclared.{total_power, earlier_max_power}`), `managym/src/flow/triggers.rs`, `managym/src/flow/zones.rs`, `managym/src/flow/mana.rs`, and `managym/src/cards/token_renames.rs`.
- **Wire & observation shape:** `TriggerCondition::Dies.per` omits `Per::Object` (`skip_serializing_if = "Per::is_object"`), preserving every existing card digest and pinned pilot. Unifying `TriggerCondition::PutsCounters` into `TriggerCondition::PutsCountersOn` (with `kind: Option<CounterKind>`, migrating the two callers in `fra.rs` and `tla.rs`) retires `TriggerCondition::PutsCounters` and classifies it in `token_renames.rs` (zero drift on `test_pinned_pilot.py`). Each declaration stamps its total and the earlier maximum; expose `max_attack_batch_power` as an append-only v11 turn-state column (`turn_state::MAX_ATTACK_BATCH_POWER`) and `PlayerTurnHistory` field + `protocol/*.schema.json` update so policies observe whether Desert Were-Worm's first-12-power threshold has already been spent this turn.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/trigger_matchers.rs` (`match_ability_activated`, line 6534, explicitly matching both stack activations and mana abilities via `departed_source_lki` and guarding against double-collection via `trigger_state.is_pending()`), `crates/engine/src/game/triggers.rs` (`matching_batched_trigger_events` at line 1641, `matching_counter_added_events_by_recipient` at line 1764).
  - **Forge:** `forge-game/src/main/java/forge/game/trigger/TriggerChangesZoneAll.java` (batch dies looking back in time via `table.getLastStateBattlefield()`), `forge-game/src/main/java/forge/game/trigger/TriggerCounterAddedOnce.java` (one occurrence per permanent per counter-placement event), and `forge-gui/res/cardsfolder/k/karlach_fury_of_avernus.txt` (`FirstCombat$ True` vs qualifying-batch tracking).
  - **XMage:** `Mage/src/main/java/mage/abilities/common/ActivateAbilityTriggeredAbility.java` (line 45: `// mana abilities have no stack object (605.3b)`), `Mage/src/main/java/mage/abilities/common/OneOrMoreCountersAddedTriggeredAbility.java`, and `Mage.Sets/src/mage/cards/k/KarlachFuryOfAvernus.java`.
- **Choice for managym:**
  1. Emit `GameEvent::AbilityActivated { player, source_object }` at both stack activation commit (`play.rs`) and mana-ability activation commit (`mana.rs`, covering simple mana taps during payment and `ManaUpfront` activations); `TriggerCondition::ActivatesAbility` indexes under its own `EventKind::AbilityActivated`, matching live or departed `ObjectLki` (so sacrificing Bolg's Company or a creature-Treasure still triggers Elrond, and mana-ability triggers wait until next priority per CR 603.3). Keep `ActivatesLoyaltyAbility` intact for `min_counters_removed` and zero pilot drift.
  2. Add `per: Per` to `TriggerCondition::Dies` and check simultaneous death batches in `triggers.rs` (mirroring `Discards { per: Per::Batch }`) using pre-departure battlefield LKI so a board wipe killing Great Fierce Bee + 3 other creatures triggers Great Fierce Bee once.
  3. Delete `TriggerCondition::PutsCounters` and widen `TriggerCondition::PutsCountersOn.kind` to `Option<CounterKind>` (`None` = any counter kind), emitting one occurrence per permanent per placement so a Goblin Orc Army triggers The Great Goblin once, not thrice.
  4. Add `AttackSize::TotalPowerAtLeast(i32)` and stamp each `AttackersDeclared` with its total power and the earlier maximum so `Attacks { per: Per::Batch, attackers: TotalPowerAtLeast(12), nth: Some(1) }` tracks the player's first qualifying 12+ power attack globally across the turn (including when Desert Were-Worm enters or blinks between combats).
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

## Card performance — MTG-705

**Route to `optimize`.** The curated search used **3.30% more retired instructions** with identical legal action counts and score digests. The six HOB 3 recipes are in commit `3c3f7d2ba2`.

### Branch comparison

The base was the synchronized merge base with `origin/main`, `aed6729703`. The candidate was `ca334c26fd`. Both used the locked release build of `bench_steps` and `bench_search`, workspace defaults, without the `benchmark` feature. Each default binary ran once on the same M4 Max (macOS 26.7.4, Rust 1.98.1). `/usr/bin/time -l` measured the binary directly.

| Workload | Base instructions | Candidate instructions | Change |
|---|---:|---:|---:|
| `bench_steps` | 36,724,817,087 | 37,381,505,196 | +1.79% |
| `bench_search` | 654,078,222,588 | 675,659,734,009 | +3.30% |

Both builds finished all 512 games in 117,146 steps with digest `14376018159429316568`. For search, all 40 legal action counts per seed, simulation counts and full score digests matched. No game or simulation hit its cap.

| Search seed | Simulations | BLAKE3 score digest on both builds |
|---|---:|---|
| 1 | 8,640 | `e4955bc8b7e09297bcc86f3a6f9f391cfd81fe7333f1e1d431b4110d4c88fe8a` |
| 2 | 7,360 | `ae1e20eb60e423777d2105a57cc675bf4449fb3c791e428a69d4a62b38c8e087` |
| 3 | 6,784 | `70c447c18e3c0622f63a2b85a784b155b01e49eab6472a7e98e6d3478300cc64` |

### HOB 3 boards

Each row below reports **millions of retired instructions** at **N = 4 / 8 / 16**. Each recipe ran separately through all default layers with native trivial-decision skipping. A temporary copy of the release example read macOS `proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions` around the layer operation, excluding board preparation and the outer fork. Its medians of three samples reproduced all 402 stock work rows and all six digests. The focused release example test also passed at all three sizes.

| Recipe | Single board operation (4 / 8 / 16) | Search reply (4 / 8 / 16) | Simulations per reply |
|---|---|---|---|
| `storied-bifur-dwarves` | Bifur entry 0.390 / 0.571 / 0.970. Cold characteristics 0.167 / 0.276 / 0.498. Priority actions 0.093 / 0.203 / 0.555. | Priority 25.9 / 53.1 / 170.4 | 28 / 44 / 76 |
| `dain-attack-tax` | Declare last attacker 0.168 / 0.226 / 0.361. Take joint payment choice 0.138 / 0.180 / 0.274. | First attacker 4.18 / 6.06 / 10.95 | 8 / 8 / 8 |
| `bolgs-company-goblin-payment` | Priority actions 1.04 / 1.35 / 2.06. Choose a Goblin to sacrifice 1.30 / 2.93 / 7.51. | Sacrifice choice 26.3 / 108.7 / 547.4 | 16 / 32 / 64 |
| `kili-mauler-equip-pricing` | Priority actions 0.070 / 0.167 / 0.480. Choose an equip target 0.091 / 0.122 / 0.183. | Equip target 16.6 / 48.2 / 195.3 | 24 / 40 / 72 |
| `elrond-mana-triggers-and-bee-wipe` | Choose maximum X 0.253 / 0.345 / 0.548. Resolve the wipe 0.586 / 1.009 / 1.981. | Choose X 17.4 / 43.9 / 133.0 | 24 / 40 / 72 |
| `gollum-modes-and-key-legendaries` | Priority actions 0.062 / 0.087 / 0.141. Discard a namesake 0.220 / 0.295 / 0.434. Choose Gollum's mode 0.170 / 0.231 / 0.332. | Namesake choice 8.82 / 25.24 / 81.57 | 16 / 32 / 64 |

Bolg's cold priority payment search made 11 / 15 / 23 calls and expanded 8 / 12 / 20 states. Its priority **search reply** grew from 165.0 to 312.6 to 710.2 million instructions at a fixed 28 simulations. The sacrifice reply grew **20.8×** for 4× as many candidates. Both equipment boards showed faster-than-linear priority enumeration. Kíli's priority search used 12.7 / 41.0 / 178.0 million instructions at 24 / 40 / 72 simulations. The X and namesake replies also grew faster than board size as their legal choice counts increased. The individual Dáin decisions stayed below 2× per doubling.

| Single-recipe stock digest over all sizes and layers | BLAKE3 |
|---|---|
| `storied-bifur-dwarves` | `e584696c56a5c3c424f0a4b3b6997b4b89ef17f13faeac58566906eb603992bc` |
| `dain-attack-tax` | `cd301efa3ab6ed516c1b3f43c3dbe4e9ab70e0e3248d052cab0febadaf4f1b99` |
| `bolgs-company-goblin-payment` | `a33a8e05bec709307058ca348247689756d57fffb025b961b77f2c058ab22138` |
| `kili-mauler-equip-pricing` | `afa53f6ff5c7442aa9e6401d35c9f143de9004191de467c364edebca2930ae77` |
| `elrond-mana-triggers-and-bee-wipe` | `89286ab32af279a884cadf75df5e740a94e3f566cff6f05e89359a867aeb77c1` |
| `gollum-modes-and-key-legendaries` | `d8919ad4c83cbb7a42def36da3df73f18be16212ddbd11129a9da51c61ed5546` |

**Scope for `engine-measure`.** Profile the default `bench_search` regression and the faster-growing cells above: Bolg priority and sacrifice, Bifur and Kíli equipment priority, Kíli equip-target search, Elrond choose-X search and Key namesake search. Use the recorded simulation counts to distinguish wider choice sets from extra work per simulation. Pre-existing shared costs belong in `engine-performance` Tasks.

### Engine measurements

The engine at `a46e359423` matches the card-perf candidate. Reusing the
uninstrumented runs above, wall times (base → candidate) were 3.10 → 2.94 s
for steps and 43.12 → 42.06 s for search. The M4 Max was shared. Retired
instructions increased in both workloads. The 35 s candidate search profile
(`sample`, 1 ms interval) reproduced the three score digests and all action
counts. Of 28,872 samples inside `flat_mc_scores`, 2,503 included
`sync_enduring_story`. Of those, 2,185 included a board rebuild. Another
320 samples included `declared_attack_tax` at declaration completion.
Inclusive samples can include a board that a later reader also needs.

| Counter-enabled workload | Layer boards, base → candidate | Trigger indexes, both | Payment witnesses |
|---|---:|---:|---|
| 512 games | 238,566 → 252,844 | 191,146 | Identical |
| Search, all three seeds | 7,325,470 → 7,772,462 | 5,732,337 | Identical per seed |

Two temporary controls isolated the incremental cost on the curated decks,
which contain neither storied nor an attack tax. Each pair used the same
diagnostic executable with one runtime switch. All four behavior digests,
legal counts and simulation totals matched the stock builds.

- Omitting storied reconciliation saved 0.43% of step instructions and 0.61%
  of search instructions. The step run still built 252,844 boards. Most
  of the inclusive cost moves to another reader. Keep the existing event
  boundaries, including before Bifur's own entry triggers and the legend rule.
- Omitting the final attack-tax query brought step boards back to the base's
  238,566. Keeping the tax and answering an empty declaration before reading
  the board took 243,413 builds, removing 9,431 of the 14,278 excess builds.
  In a separate uninstrumented pair, the empty-declaration check took steps
  from 37,275,963,545 to 37,104,516,341 instructions (−0.46%) and search from
  670,508,114,050 to 665,962,334,778 (−0.68%). These are diagnostic deltas.
  Recheck the implemented change against the stock candidate.

The six stock `bench_states` recipes at 4, 8 and 16 reproduced all 402
deterministic work rows, including the payment witnesses. Peak RSS was
42.2 MiB at size 4 and 44.3 MiB across all three sizes. The combined digest was
`1fb4dba6b7d3452881f42d4a5100754202b8e53c99432fa7dd682dba820703f6`.
A temporary copy wrapped each selected checkpoint in a named function for
sampling. It kept the three stock measurements per cell and reproduced all
45 selected work rows. The profile counts below pool the three sizes and
count each stack once within a search reply.

| Search checkpoint | Million instructions per simulation, 4 / 8 / 16 | Sampled work |
|---|---|---|
| Bolg, priority | 5.89 / 11.16 / 25.36 | 178 of 200 samples in coupled payment planning, with 15 of those re-enumerating sacrifice offers during execution. Simulation count stays at 28. |
| Bolg, sacrifice | 1.65 / 3.40 / 8.55 | 101 of 113 re-enumerating offers while executing the chosen action. |
| Bifur, priority | 0.92 / 1.21 / 2.24 | 12 of 39 checking whether activation targets exist. |
| Kíli, priority | 0.53 / 1.03 / 2.47 | 14 of 32 in that availability check. |
| Kíli, equip target | 0.69 / 1.21 / 2.71 | 22 of 38 in that availability check during search. |
| Elrond, choose X | 0.73 / 1.10 / 1.85 | 19 of 31 in payment frames. |
| Key, namesake | 0.55 / 0.79 / 1.27 | 16 of 19 in rollouts, including 8 in payment frames. |

On both equipment boards, LLDB counted 4 / 8 / 16 entries to
`activation_targets_available` and 45 / 153 / 561 to `target_is_legal`
during one cold priority action enumeration. Breakpoints were enabled at
entry to `benchmark_layers::actions` and read on return. This identifies
the quadratic work in the short priority operation independently of the
rollout samples.

### Profile-backed optimization slices

- **Empty attack declarations** — done in `0cc244f6fa`. Across 512 games, 9,431 fewer layer boards were built.
- **Selected mana costs** — done in `6fae952a6b`. Bolg executes any offered sacrifice with one witness search at all three sizes.
- **Activation target availability** — done in `71b0680ffc`. Both equipment boards check 5 / 9 / 17 targets when offering priority at sizes 4 / 8 / 16.
- **Storied reconciliation** — `09bbf83285` cut retired instructions by 0.091% for games and 0.185% for search. All 51 HOB checkpoint captures matched.
- **Ward and mana provenance** — `75884cd375` groups Forests while Teach by Example waits and distinguishes the paying Forest through Smaug’s resolution.
- **Bolg sacrifice candidates** — `4c3a0186b9` reused the layer board for the ordered scan, saving 1.81% across sizes 4 / 8 / 16 with all 28 outcomes and payment witnesses preserved.
- **Bolg upfront payment** — `1a659e8388` defers the source scan until a fork needs sources, saving a further 12.73% across the three sizes.
- **Bolg funding fork** — `8f1a282a0f` removes the clone between each final sacrifice and funding, saving another 5.52% across the three sizes.

Expected peak RSS for these local release benchmarks is under 64 MiB per process.
After each slice, run the directed rules checks in debug with cache
recomputation enabled. Compare the uninstrumented default examples with
the branch readings above, keeping native skipping, observation capacities,
ordered action counts, all four behavior digests and cap counts. Keep a
slice only with a measured reduction on its target. Elrond and Key show
both wider replies and higher per-simulation cost, but their short profiles
did not isolate a redundant branch-specific operation. General rollout,
layer evaluation and coupled-payment search remain follow-ups for
`engine-performance`.

### Empty attack declarations

On the M4 Max, the synced pass start `debd471ead` and the change used the
same locked release examples with workspace defaults. Each default
workload ran once per revision under `/usr/bin/time -l`.

| Workload | Pass-start retired instructions | With the empty-declaration check | Change |
|---|---:|---:|---:|
| 512 games | 37,274,492,135 | 37,114,461,683 | −0.43% |
| Search, three seeds | 671,628,099,239 | 666,678,368,557 | −0.74% |

Both versions finished 117,146 steps with digest `14376018159429316568`.
All 120 search action counts, all simulation totals and all three full
score digests matched. Neither curated workload hit a cap.

With counters enabled, layer board builds fell from 252,844 to 243,413,
matching the profile's empty-declaration control. Trigger indexes stayed
at 191,146 and the payment witness digest stayed at `10683495634731161688`.
The 87 Dáin rows at sizes 4/8/16 retained their outputs, payment witnesses
and aggregate digest `cd301efa3ab6ed516c1b3f43c3dbe4e9ab70e0e3248d052cab0febadaf4f1b99`.
Ten search rows needed fewer boards. Peak RSS for the Dáin workload was
41.4 MiB in both runs.

Nine directed debug checks passed in 98.92 s including the build. They
cover the cold layer board with an already-attacking token, empty and
taxed declarations, planeswalkers, grouped payment and the layer and
payment oracles. The HOB history benchmark self-test passed in 37.75 s
including the build. The pass verifier against `debd471ead` passed in
338.565 s (3 conformance, 303 rules, 2,375 card, 40 engine and 232
Python tests). Both edited Rust files pass rustfmt. Workspace rustfmt
reports the same line wrapping in `managym/src/agent/env/snapshot.rs`
on the pass-start commit.

### Bolg’s chosen sacrifice

Compared the pass start `beb37599ef` with `6fae952a6b` on the same M4 Max,
using the locked workspace release build of `bench_states` with the benchmark
feature. Running `bolgs-company-goblin-payment --sizes 4,8,16` retired
6,069,587,870 instructions before and 4,227,201,485 after (−30.35%).
Both processes peaked at 41.6 MiB RSS.

| Goblins | Plans to execute one choice | Plans for sacrifice search | Boards built for sacrifice search | Simulations in both |
|---:|---:|---:|---:|---:|
| 4 | 4 → 1 | 67 → 19 | 99 → 51 | 16 |
| 8 | 8 → 1 | 264 → 40 | 316 → 92 | 32 |
| 16 | 16 → 1 | 1,037 → 77 | 1,141 → 181 | 64 |

A temporary copy of the example recorded the full output of all 51 measured
cells, including search scores. At each sacrifice checkpoint it forked the
same decision once per offer and stepped each index with native skipping.
All 28 ordered selections, successor state digests and successor offers
matched byte for byte. The combined comparison file had SHA-256
`5a283ab3ede2f27f228d62a248e0e29a7573987e5f104cec42f9df563fac833b`.
The selected witness digest in every fork was `12641266033177862189`
for `["Spend",{"Output":0}]`. Hashing that same witness 4, 8 and 16 times
reproduced each baseline choice row. The stock aggregate includes every
payment query and changed from `a33a8e05bec709307058ca348247689756d57fffb025b961b77f2c058ab22138`
to `618b9291a97287fb650b4cde834bf429ec2c0a4f1d116b3f531b1b51d10f968a`.

The default uninstrumented examples reproduced the previous pass's 117,146
steps, all four behavior digests, 120 search action counts and zero cap hits.
Retired instructions moved from 37,114,461,683 to 37,117,223,355 for games
(+0.007%) and from 666,678,368,557 to 666,641,563,722 for search (−0.006%).

Ten directed debug tests passed in 53.73 s including compilation. They
exercise rejected stale, reserved, ineligible and unpayable selections,
Bolg and Merchant payments, and the layer and payment oracles.
The HOB history benchmark self-test passed in 45.41 s including compilation.
Both edited Rust files passed rustfmt. The verifier against `beb37599ef`
ran 3 conformance, 303 rules, 2,375 card, 40 engine and 232 Python tests.
All passed on the first run. A concurrent plan edit invalidated the
receipt, so the clean-head rerun records its time in `.cache/verify-plan.json`.

### Activation target availability

Compared the locked release examples at pass start `a127fdac40` and the
candidate `71b0680ffc` on the same M4 Max. LLDB counted calls inside one cold priority
scan on each board. The number of equipment activations examined stayed at
4 / 8 / 16. Target-legality checks fell from 45 / 153 / 561 to 5 / 9 / 17.

| Workload | Pass-start retired instructions | Candidate | Change |
|---|---:|---:|---:|
| Bifur, all checkpoints at sizes 4 / 8 / 16 | 2,217,538,388 | 1,874,218,469 | −15.48% |
| Kíli, all checkpoints at sizes 4 / 8 / 16 | 1,687,229,235 | 895,898,429 | −46.90% |
| Default 512 games | 37,115,478,152 | 37,261,776,357 | +0.39% |
| Default three-seed search | 666,726,061,457 | 669,565,225,163 | +0.43% |

All 75 Bifur and 48 Kíli work rows matched, including payment witnesses.
The Bifur digest was `e584696c56a5c3c424f0a4b3b6997b4b89ef17f13faeac58566906eb603992bc`.
Kíli's was `afa53f6ff5c7442aa9e6401d35c9f143de9004191de467c364edebca2930ae77`.
These cover the search scores and step successors. Peak RSS across the two
boards was 43.8 MiB. The default examples retained all four digests,
117,146 steps, all 120 search action counts and simulation totals, and zero
cap hits.

A temporary copy of `bench_states` forked the native priority choice for
every Cutlass and selected each target in offer order, then forked each
payment mode and settled the stack. Each board offered 28 Cutlass activations
across the three sizes, 392 target selections and 784 resolved outcomes.
The ordered actions and state digests matched byte for byte. The fork
transcripts had SHA-256 `f1331e1bacd7d68c775d3956bdf78b7144261464d3c6432a127995c0299a7d91`
for Bifur and `82644607295140138f69c6ad62f14dfceac9e6f63029c606bcc6108399edc300`
for Kíli.

Eight directed debug tests passed in 54.75 s including compilation. They
cover the two-creature minimum and ordered choices, Kíli's first equip,
Mauler's target-specific discount, unpayable targets, shared-type partners,
X-dependent division, and the layer and payment oracles. The HOB history
benchmark self-test passed in 40.03 s including compilation. Both edited
Rust files passed rustfmt. The pass verifier runs against `a127fdac40`
and records its result and elapsed time in `.cache/verify-plan.json`.

### Engine performance review, decision pass 1

**Iterate on storied reconciliation.** The equip pass met its target on both
boards. At size 16 it reduced 561 legality checks to 17 and retained all
576 resolved equip outcomes per board. Across sizes 4, 8 and 16, the fork
comparison reproduced all 784 outcomes per board. The 51 checkpoint records
from all six HOB recipes also matched byte for byte between the equip control
(`a127fdac40`) and candidate. They include the acting player's observation,
continuation and captured decision (SHA-256
`438952fc8df50428cc1c15952e2f60795640a9e5753df962ef4b846a3b78d369`).
The pass verifier at `e66759aad3` passed in 291.2 s, covering 3 conformance,
303 rules, 2,375 card, 40 engine and 234 Python tests. The review reran
six debug checks covering the layer and payment oracles, two-target choice,
storied and Dáin. All six passed.

For the whole branch, the synced base is `8dff6fcdab`. The candidate
`e66759aad3` has the same engine and benchmark sources as `71b0680ffc`.
The default examples and curated inputs match the base. Both used locked
release builds with workspace defaults on the same M4 Max. Each binary ran
once under `/usr/bin/time -l`, separately from CPU sampling.

| Default workload | Base instructions | Candidate instructions | Change | Wall seconds, base → candidate |
|---|---:|---:|---:|---:|
| 512 games | 36,725,399,357 | 37,278,733,392 | +1.51% | 3.24 → 2.54 |
| Three-seed search | 654,123,373,152 | 669,510,301,573 | +2.35% | 46.59 → 44.18 |

Both runs and the sampled candidate produced the four digests in the branch
comparison above, 117,146 steps, the same 120 search action counts, the same
simulation totals and zero cap hits. Wall time on this shared host does not
establish a throughput gain. The earlier +3.30% search reading used an older
base and candidate. The equip pass itself added 0.39% and 0.43% to the two
instruction counts while reducing Bifur and Kíli whole-recipe work by 15.48%
and 46.90%.

The candidate search profile (2 ms sampling) put 1,573 of 18,284
`flat_mc_scores` samples in `sync_enduring_story`. Of those, 1,391 included
board construction. The earlier omission control limits the incremental
cost of the whole sync to about 0.6% of search on that build. On the current
build, 110 sync samples had no `layer_board` or `compute_board` frame,
including 60 collecting the player iterator into a `Vec`. The curated decks
have no storied permanent. Steps showed the same path at lower precision
(65 of 1,363 `step_once` samples, 58 including construction). Only 43 search
samples included the equip pass's `activation_targets_available`.

All six final stock recipe digests reproduced the readings above, using the
post-sacrifice digest for Bolg. Some search replies still grow faster than
board size. From 4 to 16 Goblins, Bolg's priority search expanded 755 →
1,566 → 3,802 payment states at a fixed 28 simulations. In the candidate's
Bolg search profile, 264 of 352 samples included coupled payment, and 33
included sacrifice-candidate predicate matching. In 23 of those, payment
source discovery already held the layer board. If investigating that HOB
cost, measure resolving the asking source once per ordered scan in
`managym/src/flow/mana.rs` and `managym/src/flow/statics.rs`. Preserve
linked-exile predicates, all 28 sacrifice outcomes and their witnesses.
Elrond's choose-X and Key's namesake replies grew from 1.09 to 7.24 ms and
0.60 to 4.39 ms respectively, with simulations growing 24 → 72 and 16 → 64.
General coupled search, rollout and layer construction remain
`engine-performance` follow-ups.

### Storied reconciliation after the ability-resolution sync

The pass started at `ac00a3567d`. The locked workspace release examples ran
on the same M4 Max with default features. Each engine ran the full game and
search workloads twice, in control/candidate/candidate/control order.
The synced main parent `879aee0a37` ran each workload once.
The table gives process-wide retired instructions from `/usr/bin/time -l`.

| Workload | Control, runs 1 / 2 | Candidate, runs 1 / 2 | Change in mean | Synced main | Candidate vs main |
|---|---:|---:|---:|---:|---:|
| 512 games | 37,244,612,861 / 37,206,485,271 | 37,210,533,664 / 37,172,798,814 | −0.091% | 36,894,543,022 | +0.81% |
| Three-seed search | 677,914,577,544 / 677,877,738,902 | 676,631,784,239 / 676,658,127,184 | −0.185% | 662,946,466,524 | +2.07% |

The ability-resolution sync changed the curated trace since the equip pass.
Main, control and candidate completed 117,147 steps with digest
`1676816197134017414`. The 120 legal-action counts, three full search score
digests and simulation totals (8,640 / 7,232 / 6,720) matched, with zero cap
hits. The four numeric digests match the synced Engine Budget baseline.

At sizes 4, 8 and 16, the six stock HOB recipes reproduced all 402 work rows
and their combined digest `a261cb34d04acaad853df3248e37ebdef96ab753ef99c72cc99c49a158279537`.
The 51 checkpoint captures matched byte for byte, including the equip pass's
SHA-256 above. The Bifur recipe retained all 75 work rows and its existing
digest. Both builds peaked below 45 MiB RSS on the six-recipe run.

Bolg still expanded 755 / 1,566 / 3,802 payment states at 28 simulations
per priority reply. Its sacrifice-candidate scan remains a performance
follow-up once the payment-choice regression below is resolved.

### Payment-choice counterexample from the sync

The new two-controller test and the existing Bifur test both passed. The
latter checks designation before the legend rule, persistence after the
qualifying permanents leave, and separate targets for Bifur's doubled entry.
Nine directed debug checks, including the layer and payment oracles, passed
in 53.69 s. The HOB benchmark self-test passed in 43.06 s. The card crate
check passed in 7.42 s. Times include compilation.

`b244381421` updated the synced ward test to check the mana total on
`SpellLki.spent`; the test passed in 3.58 s. The companion
`stx::ward_counter_preserves_the_copy_and_groups_later_forest_payments`
exposes a contradiction with Slice 3a. After ward counters Giant Growth,
Teach by Example's pending copy still names that spell. Emerald Charm
untaps the Forest that paid for it. Casting the next Growth with two
equivalent untapped Forests presents `PayOrNot` instead of reaching
`Priority` after the forced payment.

In `managym/src/flow/interchangeable.rs`, the reference census marks the
old mana source whenever a trigger has the departed spell as its context.
Teach by Example needs the spell's copiable values. Smaug's
`TriggeringSpellManaFrom` condition can actually read the original mana
source. Review which pending, placing, stacked and resolving programs can
read that source. Require the ward case to skip payment and Smaug's
Treasure-source case to retain provenance before resuming performance work.

The same ward case failed at the same decision on an archive of the
pass-start commit `ac00a3567d`, with only the receipt-total assertion
adapted so the test binary could compile. The rerun of
`uv run --no-sync python scripts/verify_plan.py run --base ac00a3567d`
passed 3 conformance, 304 rules and 2,378 of 2,379 card tests, including
Smaug's Treasure-source case. The ward payment was the sole card failure.
The verifier stopped there. Its remaining engine tests, extension build
and Python checks await the rules repair.

### Engine performance review, decision pass 2

**Iterate on the ward payment choice.** The storied change at `09bbf83285`
met the previous pass's target. Review at `b8d20964ee` reproduced the
paired instruction deltas from the saved release runs and checked all four
curated digests against the synced baseline. The candidate saved 0.091% of
game instructions and 0.185% of search instructions against `ac00a3567d`.
Its costs remained 0.81% and 2.07% above synced main (`879aee0a37`).
The two control game counts bracket one candidate count, so the game
estimate is less precise than the search result. All 402 HOB work rows
and 51 checkpoint captures matched across the storied change.

Separate 2 ms CPU samples of the current release binaries reproduced the
same game and search outputs. Of 1,351 search samples in
`sync_enduring_story`, 1,211 also included `compute_board` (16,030 samples
in `flat_mc_scores`). In games, 15 of 16 storied samples included
`compute_board`. These inclusive counts measure where board construction
runs. They cannot predict the savings from removing a call when a later
reader needs the same board.

The directed debug rerun passed both storied tests and Smaug's actual
Treasure-mana test. Ward again offered an unnecessary Forest payment.
The archived control reproduces that failure, isolating it from the
storied optimization. In `flow/zones.rs` the retained spell copy already
strips its mana with `without_mana()`. The separate receipt scan in
`managym/src/flow/interchangeable.rs` marks payers for *every* trigger
with that spell as its context. Start the repair there, using the trigger
readers in `managym/src/flow/triggers.rs`. Require the existing ward test
in `managym/cards/tests/cards/stx.rs` to reach priority and resolve the
copy, and the Smaug test in `managym/cards/tests/cards/hob.rs` to draw
after the original spell is countered.

After both pass, resume the interrupted verifier and repeat the paired
release checks. Bolg's 755 / 1,566 / 3,802 payment states at a fixed 28
simulations remain the profiled large-board follow-up. Measure the
sacrifice scan against all 28 existing outcomes before accepting a gain.
General layer construction and rollout work stay with `engine-performance`.

### Ward payment and Treasure provenance

The pass started at `0f24a05d42`, after the runtime vocabulary sync. In
`75884cd375` the reference census visits a departed spell’s mana origins
when a pending, placing, stacked or resolving trigger reads them. It uses
the trigger’s intervening condition and the effects of its selected modes.
A resolving trigger stays on the stack through its final instruction.

The ward fixture reached priority immediately after the second Growth’s target
choice. The original copy then resolved, leaving the Ogre 8/8. In the Smaug
fixture, two tapped Forests had paid for different spells. Countering the
Treasure-funded Runeclaw Bear left its Forest distinct until Smaug drew
the card, then the Forests grouped. The modal, payment and layer checks
also passed (five directed tests in 125.39 s including compilation).
The settled-spell interchangeability regression passed in 3.29 s and the
debug HOB benchmark self-test passed at all three sizes in 47.99 s.

The pass verifier completed in 392.975 s. It passed 3 conformance tests,
304 rules tests, 2,380 card tests and 40 vector engine tests, rebuilt the
CPython 3.13 extension and passed 234 Python tests.

The default locked release binaries ran twice per commit on the same M4 Max
in control/candidate/candidate/control order. The table reports process-wide
retired instructions from `/usr/bin/time -l`.

| Workload | Control runs | Candidate runs | Change in mean |
|---|---:|---:|---:|
| 512 games | 37,320,051,727 / 37,302,582,754 | 37,228,102,021 / 37,205,848,519 | −0.253% |
| Three-seed search | 673,311,873,909 / 673,594,794,445 | 671,964,929,386 / 671,951,836,763 | −0.222% |

All four Engine Budget digests matched. Games took 117,147 steps and search
preserved all 120 action counts, three full score digests and simulation totals
with zero curated cap hits. Across the six HOB recipes at sizes 4, 8 and 16,
all 402 work rows and the combined digest matched the preceding Storied pass.
All 51 checkpoint captures were byte-identical (SHA-256
`438952fc8df50428cc1c15952e2f60795640a9e5753df962ef4b846a3b78d369`).
The board run took 1.36 s and peaked at 44.4 MiB RSS. Bolg still expanded
755 / 1,566 / 3,802 payment states at a fixed 28 simulations per priority
reply.

### Bolg sacrifice-candidate scan

Compared `09f63efde7` with `4c3a0186b9` on the same M4 Max. Mana source
discovery passes its existing layer board to the sacrifice scan. An
announced activation borrows the board once while enumerating its remaining
sacrifices. Both paths use `LayerBoard::matching_permanents`, which resolves
the asking source once and visits the player's battlefield in offer order.

| Goblins | Control instructions | Candidate instructions | Change |
|---:|---:|---:|---:|
| 4 | 743,640,192 | 736,637,965 | −0.94% |
| 8 | 1,181,523,317 | 1,165,619,594 | −1.35% |
| 16 | 2,575,748,075 | 2,524,293,228 | −2.00% |

These are process-wide `/usr/bin/time -l` counts for the locked release
`bench_states bolgs-company-goblin-payment` recipe at each size. A single
process running all three sizes saved 1.81% in both run orders and peaked
below 42 MiB RSS. Priority search still expanded 755 / 1,566 / 3,802
payment states at 28 simulations.

A fork at every sacrifice index reproduced all 28 actions, successor state
digests and next offers. Each fork made one payment plan with witness digest
`12641266033177862189`. The full recipe output and fork comparison was
byte-identical (SHA-256 `d281feab7351dcc755556d8cd0471afc56649997a924f47df73e3b804eeb1bd6`).
All six HOB recipes matched on 402 work rows and 51 checkpoint captures.
The default release games and search matched all four Engine Budget digests,
117,147 game steps and 120 search action counts with zero curated cap hits.
Their instruction counts moved +0.002% and +0.010%, respectively.

Five directed debug tests passed in 48.41 s including compilation. They
covered Bolg's joint payment, namesake sacrifice offer order, stale and
reserved objects, the payment cache and layer validation. The HOB board
self-test passed in 36.66 s. The pass verifier against `09f63efde7` passed
in 284.543 s across 3 conformance, 304 rules, 2,380 card, 40 vector engine
and 234 Python tests. All profile-backed HOB slices are ready for review.

### Engine performance review, decision pass 3

**Iterate on Bolg’s zero-mana fee.** The ward repair and the sacrifice scan
met the previous review’s criteria. The candidate groups the Forests after
ward counters the spell and retains Smaug’s Treasure provenance until the
draw. Review reproduced the 1.81% instruction saving on Bolg’s board from
the paired receipts. All 28 ordered sacrifice outcomes and payment witnesses,
402 HOB work rows and 51 checkpoint captures matched their control. Eight
directed debug checks passed again, including both card regressions, stale
and reserved sacrifices, and the payment and layer cache checks.

The synced main parent was `0bd39f924b`. Review head `37f69a2993` has the
same engine, content and benchmark sources as the measured `4c3a0186b9`.
The default locked release examples used the same curated inputs and Cargo
profile on the M4 Max. The table pairs a fresh main run with the saved
candidate run. Wall times on the shared host do not establish a speedup.

| Workload | Main instructions | Candidate instructions | Change |
|---|---:|---:|---:|
| 512 games | 36,830,079,151 | 37,210,005,604 | +1.03% |
| Three-seed search | 662,139,186,008 | 671,959,538,637 | +1.48% |

Both builds and the separate candidate CPU profiles matched on 117,147
steps, all four budget digests, 120 action counts, three full score digests
and simulation totals, with zero curated cap hits. Of 35,602 search
samples in `flat_mc_scores`, 2,832 included storied reconciliation and
2,581 of those included board construction. The earlier omission control
showed that later readers can pay that construction cost. General layer
construction and rollout performance remain with `engine-performance`.

Bolg’s priority search still expanded 755 / 1,566 / 3,802 payment states
at a fixed 28 simulations. Its search profile across both checkpoints put
155 of 182 samples in coupled payment, including 35 in
`pure_payment_model` under `CoupledSearch::visit`. LLDB isolated extra
work while offering the new card’s sacrifice choice. Each candidate has
already been selected on its fork when `CoupledSearch::expand` constructs
and reserves a source model. Bolg owes zero mana. The solver proceeds to
`fund_upfront` without consulting that model.

| Goblin offers | Model constructions in one offer enumeration | Battlefield permanents visited between selecting each Goblin and funding, summed over all offers |
|---:|---:|---:|
| 4 | 13 | 44 |
| 8 | 25 | 152 |
| 16 | 49 | 560 |

The visit count covers only the interval from `apply_mana_cost_choice` to
`fund_upfront` inside `mana_chosen_cost_actions`. At 16 offers it is 16
scans of 35 permanents. This identifies quadratic work on the card’s own
decision, independently of rollout width. Elrond’s choose-X and Key’s
namesake replies also grow faster than board size as their replies widen.
Their profiles have not isolated another redundant card operation.

In `managym/src/flow/mana/coupled.rs`, test deferring source-model
construction until expansion needs sources. Keep the native funding,
reservation and witness rules. On `bolgs-company-goblin-payment`, require
zero source visits in the measured interval and fewer release instructions
with all 28 outcomes and witnesses intact. Recheck nonzero fees, nested
payments, reserved objects, the six HOB recipes and both default examples.
Pass 4 measured the saving below.

### Bolg upfront payment

Pass 4 compared `1a659e8388` against the saved release control at
`4c3a0186b9`, whose engine, content and examples match the pass start
`c0c4ea73e6`. The fork now tries to pay an activation fee from its pool
once the tap and sacrifice choices are complete. Both paths that need a
source model apply the same caller reservations and payment permissions.

| Goblin offers | Source visits before → after | Release instructions before → after | Reduction |
|---:|---:|---:|---:|
| 4 | 44 → 0 | 736,637,965 → 660,766,716 | 10.30% |
| 8 | 152 → 0 | 1,165,619,594 → 1,023,261,062 | 12.21% |
| 16 | 560 → 0 | 2,524,293,228 → 2,219,331,547 | 12.08% |

LLDB counted visits from each selected Goblin to its upfront funding call
within one offer enumeration. Both interval endpoints fired once per Goblin.
The locked release `bench_states bolgs-company-goblin-payment --sizes 4,8,16`
retired 3,577,666,673 instructions versus 4,099,740,003 in the control.
Every sacrifice index yielded the same ordered offers, successor state and
payment witness. All 402 deterministic work rows and 51 checkpoint captures
across the six HOB recipes matched. The combined recipe digest was
`a261cb34d04acaad853df3248e37ebdef96ab753ef99c72cc99c49a158279537`.

Thirteen directed debug tests passed in 50.55 s including compilation.
They cover the final zero-mana sacrifice, nonzero fees, nested payments,
reserved and stale objects, Bolg, Smaug, ward and both cache oracles.
The debug HOB benchmark checkpoint test passed in 36.91 s including compilation.

The default release examples matched the control and synced main on all four
budget digests, 117,147 game steps, 120 search action counts, three full score
digests, simulation totals and zero cap hits. The 512 games retired
37,206,647,256 instructions (−0.009% versus the pass control, +1.02% versus
synced main). Three-seed search retired 671,776,017,970 instructions
(−0.027% versus the pass control, +1.46% versus synced main).

The pass verifier from `c0c4ea73e6` through `d2ebd8cdf0` passed in
275.078 s with 2,727 Rust and 234 Python tests. The next step is review.

### Engine performance review, decision pass 4

**Iterate on one game clone per offered sacrifice.** Pass 3 asked for zero
source visits between the last sacrifice choice and funding. Pass 4 met
that target at 4, 8 and 16 Goblins. The paired release receipts show 12.73%
fewer instructions across the three boards. All 28 ordered outcomes and
payment witnesses, 402 work rows and 51 checkpoint captures matched.
Review reran the 13 directed debug tests, including nonzero fees, nested
payments, ward, Smaug and both cache checks. All passed.

Review head `a74671a780` has the engine and benchmark sources measured at
`1a659e8388`. The paired default release receipts on the M4 Max show
1.02% more instructions for games and 1.46% more for search than synced
main `0bd39f924b`. Fresh candidate CPU profiles reproduced the four budget
digests, all 117,147 steps, the ordered action counts, full score digests
and simulation totals, with zero cap hits. The profiles sampled no coupled
payment planning under curated stepping or search. Of 2,915 search samples
in storied reconciliation, 2,629 included board construction. The earlier
omission control showed that later readers absorb much of this work.
General layer and rollout cost remains an `engine-performance` follow-up.

Bolg's priority search still expanded 755 / 1,566 / 3,802 payment states
at a fixed 28 simulations. In a fresh 1 ms profile of both Bolg search
checkpoints, 136 of 183 search samples included coupled payment planning.
Ten samples landed inside the specific `Game::clone` immediately before
`fund_upfront`. LLDB counted that call from the last sacrifice selection to
funding in one offer enumeration. It ran 4 / 8 / 16 times, once per Goblin.
For a zero fee, `CoupledSearch::expand` returns on both funding success
and failure. It has no alternative that needs the original fork.

In `managym/src/flow/mana/coupled.rs`, let funding consume the owned game
and suspended decision when it is the only continuation. Preserve the
search for alternative sources when paying a nonzero fee from the pool
cannot complete the enclosing payment. Measure against `1a659e8388` with
`bolgs-company-goblin-payment` at 4, 8 and 16. Accept the change if the
measured interval loses all 28 extra game clones, release instructions
fall, and every outcome and witness matches. Repeat the nonzero and nested
debug cases, six HOB recipes and default release examples. This pass
measured the copies. Their removal has no measured speedup yet.

### Bolg funding fork

Pass 5 began at `ca216b7c48`, which matches the measured control
`1a659e8388` in engine, examples and content. In `8f1a282a0f`, funding
takes the search's game and suspended activation when the fee is zero or
the fixed-tap budget is exhausted. With a nonzero fee and other sources
available, the search keeps its original game to try a different payment.

| Offered Goblins | Game clones before → after | Release instructions before → after | Reduction |
|---:|---:|---:|---:|
| 4 | 4 → 0 | 660,766,716 → 627,250,024 | 5.07% |
| 8 | 8 → 0 | 1,023,261,062 → 961,983,275 | 5.99% |
| 16 | 16 → 0 | 2,219,331,547 → 2,119,090,964 | 4.52% |

LLDB counted calls to `Game::clone` from the final sacrifice selection
to entry into funding. Both endpoints fired once per offer. The combined
locked release Bolg run retired 3,380,229,684 instructions, down from
3,577,666,673. All 28 ordered choices, successor states and payment
witnesses matched. All 402 work rows and 51 checkpoint captures across
the six HOB recipes matched, including the combined recipe digest
`a261cb34d04acaad853df3248e37ebdef96ab753ef99c72cc99c49a158279537`.

All 15 directed debug tests passed (48.04 s build, 0.37 s tests).
The new nonzero-fee case activates a mana ability with green already
in the pool. The Mountain pays the generic fee, preserving the green
for the enclosing black-green payment.

The debug HOB checkpoint test passed in 0.46 s after a 37.23 s build.
Both uninstrumented release examples matched all four curated digests,
117,147 game steps, 120 ordered search action counts, three score digests,
simulation totals and zero cap hits. Games retired 37,205,621,964
instructions (−0.003% from the control), and search retired 671,764,489,997
(−0.002%). The scoped performance passes are complete.

The pass verifier from `ca216b7c48` through `6ca199328e` passed in
248.570 s with 2,727 Rust and 234 Python tests.

### Engine performance review, decision pass 5

**Advance to compress.** Pass 4 identified one extra game clone between
each final Goblin selection and funding. The paired debugger counts fell
from 4 / 8 / 16 to 0 / 0 / 0, with funding still reached once per offer.
The combined Bolg run retired 5.52% fewer instructions. Review compared
all 28 ordered sacrifice outcomes and payment witnesses, all 402 HOB work
rows and 51 checkpoint captures against the pass control. They matched.
All 15 directed debug tests passed again, including the nonzero fee that
must preserve pooled green, nested payments, ward, Smaug and both cache
checks.

The M4 Max release receipts use the workspace defaults for both curated
examples. Synced main `ab834416e6` has the same engine, benchmarks and
content as the measured main `0bd39f924b`. Review head `b2bff57e14`
differs from measured candidate `8f1a282a0f` only in notes.

| Workload | Synced main instructions | Pass 4 control | Pass 5 candidate | Candidate vs. main |
|---|---:|---:|---:|---:|
| 512 games | 36,830,079,151 | 37,206,647,256 | 37,205,621,964 | +1.02% |
| Three-seed search | 662,139,186,008 | 671,776,017,970 | 671,764,489,997 | +1.45% |

Both default examples and fresh candidate CPU profiles matched on
117,147 steps, all four budget digests, 120 ordered action counts, three
full score digests, simulation totals and zero cap hits. The pass changed
curated instruction counts by less than 0.003%. Neither curated profile
sampled coupled payment planning during play. Of 2,647 search samples
in storied reconciliation, 2,412 included board construction. The earlier
omission control showed that later readers absorb much of this cost.

Bolg priority still expands 755 / 1,566 / 3,802 payment states at 28
simulations. Across its two search checkpoints, 94 of 124 samples included
coupled payment planning and only one included the sacrifice candidate
scan. Elrond's choose-X and Key's namesake replies also grow superlinearly
as their simulations rise from 24 to 72 and 16 to 64. The profiles and
controls identify no further redundant HOB operation. General payment
search, layer construction and rollout cost remain `engine-performance`
follow-ups. The Bolg saving applies to its constructed boards.

---

## Slices (in build order, riskiest primitive first)

### Slice 1 — done (`0b4de625e`..`dcf7e2008`)

Storied, `Player::enduring_story`, `Condition::HasEnduringStory`, conditional `TriggersAdditionalTime`, `token.dwarf_2_2_r` and the 7 storied Dwarves; ledger updated. `verify_plan.py run --base 80d26ad7f` passed in 363 s (2,299 card tests, rules, conformance, engine lib, 326 Python tests); `tests/semantic/test_text_observation.py` passed separately.
Findings for later passes:
- The designation is reconciled by `Game::sync_enduring_story` (`flow/enduring_story.rs`) at the top of each `drain_pending_events` batch, in `settle_event_boundary`, in `stabilize_before_priority` and in `scenario_refresh_priority`. A sync only after battlefield entry missed Bifur's own trigger, because entry events reach trigger matching before stabilization. `card-perf` should time the per-batch layer-board read on `storied-bifur-dwarves`.
- `TriggersAdditionalTime` wraps `AdditionalTriggers { predicate, condition }`. Its hand-written `Serialize` emits the bare predicate when there is no condition, so Katara's learning tokens are unchanged.
- The v11 player width is now 79 (`ENDURING_STORY` = 78). The archive reader first truncates that column for every earlier writer. `tests/env/test_observation_batch_archive.py` still lacks a "pre-storied" parameter carrying main's current schema hash; add it at the final handoff, when that hash can be read from a main-built extension.
- Token names render as "Dwarf Token".

### Slice 2 — done (`3c70dd99c`, ledger `a17a66cea`)

`StaticAbility::AttackTax { cost, condition }`, `StaticKinds.attack_tax`, joint per-declaration affordability, CR 508.1d requirement exemption, tax payment before `AttackersDeclared`, grouped declaration parity and Dáin, Lord of the Iron Hills; ledger updated. `verify_plan.py run --base 842a3bb7e` passed in 237 s.
Findings for later passes:
- There is no `PaymentTarget`; the tax is a committed `Decision::Payment` (a resolution payment with no source, offered as `PayOrNot`) suspended from the DeclareAttackers turn-based action. `CombatState.attack_tax_charged` (in the canonical combat hash) marks it begun and clears when the declaration finishes. Grouped declarations read the declared attackers from combat state while that payment waits.
- `Game::attack_affordable` runs one `payable_with_help` search per taxed target offered, reserving a non-vigilant attacker's tap. `card-perf` should time it on `dain-attack-tax`.
- Untested edges (see `scratch/questions.md`): two attack taxes summing (Dáin is legendary; needs a second taxing card), a vigilant mana creature paying its own tax, and "can't attack alone" partners under a tax.

### Slice 3a — done (`50f9f4ace`, review rows `3faf7d581`)

`SpellLki.spent: PaymentReceipt`, `Condition::TriggeringSpellManaFrom(CardPredicate)` (intervening-if, live or last-known spell), `AddOneColorManaValue.restriction: Option<ManaRestriction>`; Smaug, Wicked Worm and Woodland Weavemaster. Review rows for every built HOB 3 card removed from `.lf/wave/coverage/review.jsonl` (the November ledgers are frozen since the MTG-597 merge). `verify_plan.py run --base fe2c7922d` passed in 155 s (2,305 card tests, engine lib and rules, 292 Python tests).
Findings for later passes:
- The condition is named for the triggering spell it reads, beside `TriggeringSpellMatches`; it needs only `TRIGGERING`, so it fits intervening-if checks.
- `SpellLki` now hashes and canonicalizes its receipt's objects (`interchangeable.rs`), which can move the Engine Budget digest.
- Mana abilities are not offered at an idle priority; floating Treasure mana in tests needs `Scenario::allow_priority_floats`.
- `AddOneColorManaValue` keeps `creature_purposes` (chosen-type purposes) beside the new fixed `restriction`. Folding both into one `ManaRestriction` with chosen-type spend predicates would retire `creature_purposes` tokens (pinned-pilot drift); left for review.

### Slice 3b — done (`d1fc757be`)

`Obligation::Choose { how: Tapped | Sacrificed }`, `ManaSource.owed`, `ManaUpfront.sacrifice_remaining` with chosen objects on `ManaUpfrontActivation.chosen` (sacrificed with the other costs in one event); Bolg's Company. The mana-suffix whitelist is the CR 605.1a guard (tested on constructed draw and mill activations). `verify_plan.py run --base d61a7545e` passed in 286 s; hob (69), observability (101), catalog, merchant counted-tap and engine `mana::` (116) roots passed.
Findings for later passes:
- The directed test uses Deadly Dispute for the spell's sacrifice; Stir Up Trouble (Slice 7) should add its `AnyOf` case to the same test.
- Pure search clears a sacrificed candidate's presence, so it can't tap that Goblin for mana after choosing it; the real rules allow tapping it first. Only a Bolg-like ability with a mana fee could notice (see `scratch/questions.md`).
- An upfront activation with a chosen sacrifice is always treated as rule-changing, so its payment runs the coupled search. `card-perf` should time `bolgs-company-goblin-payment`.

### Slice 4 — done (`100e9a2a0`, fixes `44fece28c`)

`ActivatedAbilityDefinition.equip`, `StaticAbility::EquipTargetingThisCostsLess` / `FirstEquipZeroCost`, `PlayerTurnHistory.equip_abilities_activated` (v11 turn column 29), shared `activation_target_reduction` pricing, Kíli's {0} as a leading payment `AnyOf`; Dwarven Mauler and Kíli the Resourceful. `verify_plan.py run --base 2499d1a72` at `44fece28c` passed in 533 s (2,307 card tests, rules, conformance, interchangeable, engine lib, 897 Python tests, including the archive, text-observation and snapshot-rollout tests).
Findings for later passes:
- Slice 3a regression, fixed in `44fece28c`: `spell_lki` is never pruned, and the census marked every recorded receipt's mana sources, so lands that once paid for a spell stopped folding and trivial payments became decisions (seen as `test_snapshot_rollouts` root-identity failures). The census now marks a departed spell's receipt only while a pending, placing, stacked or resolving trigger has that spell as its context. `interchangeable::lands_that_paid_a_resolved_spell_stay_interchangeable` covers it.
- The local venv needs `uv sync --locked --inexact --extra evaluation` for `duckdb` (`tests/eval/test_pairing_play.py`).

### Slice 5a — done (`7748abe5b`)

`GameEvent::DeathBatch` (trigger-only, one per simultaneous event batch) + `Dies { per }`; `GameEvent::AbilityActivated` (trigger-only, emitted from stack activation and both mana paths only while the `TriggerIndex` watches it) + `ActivatesAbility { who, source }`; `PutsCounters` folded into `PutsCountersOn { kind: Option<CounterKind> }` (token retired). Elrond, Great Fierce Bee, The Great Goblin with directed tests in `hob.rs`; the Elrond test fails with emission disabled.
Partial verify (`verify_plan.py run --base da561f535`, stopped before Python tests): 2,310 card tests, 302 rules, conformance and engine lib selections passed; rerun to completion before review.
Findings for later passes:
- Mana abilities are not offered at bare priority; tests drive them by paying for a spell.
- `PutsCountersOn { kind: None }` fires per `CountersPut`, which is per kind (questions.md).

### Slice 5b — done (`99c0fe1e9`)

`AttackSize::TotalPowerAtLeast(u32)`; `AttackersDeclared` stamped with `total_power` and `earlier_max_power` instead of a `TurnState.attack_batch_powers` log (questions.md); `PlayerTurnHistory.max_attack_batch_power` with v11 turn column 30, six protocol schemas, text observation, `public_api.json`; Desert Were-Worm. `hob::desert_were_worm_triggers_on_first_12_power_attack_only` covers an armed worm after a 5-power combat, the 13-power trigger (untap + combat without a main phase) and no rearm for a new Were-Worm object; it fails with the earlier-max check removed. hob (74), observability (102) and the four protocol schema tests passed.
Verify: `verify_plan.py --base 297a6092a0 run` was stopped during the engine conformance build (run ended); rerun it, plus `tests/model/test_pinned_pilot.py` for 5a's retired token. Slice 5a's Python tests are still unverified.

### Slice 6 — done (`e4ee2714b`)

`EntryChoiceKind::Parity` / `EntryChoice::Parity(Parity)` + `SourceRelation::ChosenParity` (stack mana value with X; zero even), `chosen_parity` fact kind 22 (archive drops it for earlier writers), `SourceRelation::NamesakeOfLegendaryYouControl` (bound in `with_predicate_source` from the asking source's controller's layered board), `EffectValue::GraveyardsAtLeast { cards }` (read in the shared evaluator; layers watch graveyards), `PlayerSelector::TargetClause` selecting every legal player target in APNAP order; Gollum, Key to the Side-Door, Master's Councillors, The Master of Lake-town, Gleaming Splendor (+ Scryfall fixture rows). hob (78), observability (102), catalog (23), state predicate and engine value/layout lib tests passed.
Findings for later passes:
- Plan said `CardPredicate.same_name_as_controlled` and `EffectValue::GraveyardsAtLeast { who, min }`; built a `SourceRelation` and a whole-game count instead (questions.md).
- Untested edges: life *payment* triggering The Master of Lake-town (test support has no public life-payment helper), Gleaming Splendor with one target gaining hexproof, and a flickered Gollum's fresh parity and mode set. Slice 7 or review should add the payment case with a real life-paying card (Desolation Prowler).
- `PlayerSelector::TargetClause(_)` still describes as "target player" in ability text.

### Slice 7 — done (`f84b1fa99`, ledger `67f2266f0`, receipts `793f4169c`, widths `2799ac64f`)

The 26 composing cards and `token.bear_2_2_g`; `Effect::one_mana_of_any_color` (moved from a TLA helper) feeds Desolation of Smaug's four one-color Dragon-only picks; ferocious attacks are `ActiveIf`, Nasty Little Rabbit keeps an intervening if; the five tapped duals share `hob_tapped_dual`. Twelve directed tests in `hob.rs` (Belladonna's countered trigger, ferocious vs intervening-if removal, Uncover's second draw paying off Apothecary and Bard, Stir Up Trouble's sacrifice-or-{4}, Dragon-only mana, the Lonely Mountain's entry and reduction). Ledger: implementation rows for all 48 HOB 3 cards (HOB 2's 41 rows stay with MTG-706). Scryfall fixture rows appended for the 26.
Findings:
- Every frozen semantic-kernel case and the authored match moved digests (catalog content digest and state hashes; commands unchanged), so this slice records `hob-3-event-history` receipts: `conformance/semantic-kernel-w17-v6/evidence-hob-3-event-history.json`, the authored-match authority and parity receipts, with `AUTHORITY_SHA256`/`TERMINAL_STATE` rebound and `conformance/README.md` updated.
- `tests/model/test_input_scales.py` pinned the player and turn-state widths; Slices 1, 4 and 5b widened them to 104 and 39.
- Still open: the `tests/env/test_observation_batch_archive.py` "pre-storied" parameter needs main's schema hash from a main-built extension (Slice 1 finding); the HOB `bench_states` recipes for the six stress shapes are `card-perf`'s.

### Pass 8 — done (see commit "Say each target player for multi-player clauses")

`TriggerText.multi_player_clauses` marks clauses whose player spec may take more than one target; `PlayerSelector::TargetClause(n)` then reads "each target player" (Gleaming Splendor), one-player clauses unchanged; doc comment fixed. Directed tests: `player_clauses_with_several_targets_read_each_target_player` (engine lib) and `hob::paying_life_for_desolation_prowler_mills_to_the_master_of_laketown`. No text fixture moved. Also aligned `trigger_descriptions_fill_one_template_per_event` (failing since Slice 5a, outside the handoff's lib selection) with the renderer's "(Goblin or Orc) permanent" wording. Checks: `cargo test --lib` (718), `-p managym-cards --test hob` (127), `verify_plan.py run --base HEAD` passed in 265 s.

## Review targets

All met by pass 8 (`95c5feb196`), checked in code at realign: `TargetClause` doc comment (`managym/state/src/ability.rs:1348`) names every legal player target in APNAP order; `ability_description.rs` reads "each target player" only for multi-player clauses (lib test `player_clauses_with_several_targets_read_each_target_player`); `hob::paying_life_for_desolation_prowler_mills_to_the_master_of_laketown` exists. Concept review 1 raised no other `Fix here` finding. Next step is `ship-review`, which decides finding 1 (below) and the Uncover X = 0 reading.

## Deferred findings

- **File Task — fold one-color mana restrictions (review finding 1).** `Effect::AddOneColorManaValue` has both `creature_purposes` (chosen creature type) and `restriction` (fixed, added in Slice 3a for Woodland Weavemaster); `materialize_one_color_mana` keeps the chosen-type one when both are set. No card sets both. Work: add chosen-subtype `SpendPredicate`s bound to the source's `EntryChoice::CreatureType` at materialization, delete `CreatureManaPurpose`, migrate the chosen-type cards, record the token rename, pinned-pilot check, fresh Academy fixture. Reason: moves learning tokens of existing chosen-type cards, needing pinned-pilot drift approval this Task lacks. Passed over: a mutually exclusive enum on the effect (same token change, keeps a second restriction vocabulary). `ship-review` decides.
- **Drop (note) — review notes N1–N5:** `cycling`/`equip` flags could be an enum; Kíli's `{0}` chosen at payment not announcement (no card observes it); loyalty activations emit two events; `PermanentsDied` vs `DeathBatch` naming; `PutsCountersOn { kind: None }` fires once per kind. None changes play in the catalog.
- **Drop (note) — Uncover the Moon-Letters with X = 0** draws nothing and discards nothing ("if you do" keys on cards drawn). Kept; `ship-review` may confirm.
- **Drop (note) — untested edges:** Gleaming Splendor with one hexproof target, a flickered Gollum's fresh parity, a countered Queen of Dale recruit under Necrodominance, Uncover's mana-spent reading under cost reduction, the four undirected `hob_tapped_dual` sacrifice targets.
- **Not verified here:** Dáin tax and storied badges on a rendered Academy board; the `test_observation_batch_archive.py` "pre-storied" parameter (needs main's schema hash from a main-built extension); HOB `bench_states` recipes for the six stress shapes (`card-perf`).
- **Plan location.** This Task's plan is `scratch/plan.md`; `.lf/scratch/plan.md` is MTG-706's (HOB 2) plan inherited through the HOB 2 merge from `main`. Leave it; delete both scratch trees in the pre-land commit as usual.

## Handoff check log

### Compress handoff

Checked `c510365326` with the payment changes from `c06b65ebe9`.
Mana abilities and unpaid obligations share the candidate set, payment method
and outstanding count. The directed sacrifice fixture offers a tapped Ogre
before an Ogre that left and returned. It rejects the source, the reserved
Ogre, the stale appearance and a Bear with the wrong name.

- `cargo check -p managym-cards` passed. The focused debug run passed 299
  tests, including all 128 HOB tests, 3 conformance tests, 12 Scryfall
  catalog tests and 23 state-edit tests.
- The rebuilt CPython 3.13 development extension passed 58 Python checks
  covering text labels, observed fields, model input scales and game state
  edits. Its world card digest matched the pre-compress extension,
  `0aaf00041992c3e4965736a52fe1c5aec167e8fef3d9eafbde8cff66c25cc420`.

### Earlier implementation checks

Sync onto `879aee0a37` keeps resolving abilities on the stack. The payment
census reads their spell references there, including when a departed
spell's mana receipt is still needed. The combined
`hob-3-event-history-ability-resolution` receipts supersede the original
HOB 3 recordings. Semantic recording covered 14 cases and 2,810 Commands.
Eleven trace digests changed from the original HOB 3 recording, with the
same command counts, outcomes and terminal hashes. The Academy parity
recording reproduced 174 Commands and 1,050 viewer comparisons and
captured the resolving ability at revisions 53, 66, 71 and 90.

Tested commit `3a4702e9ff` (only `scratch/` changed after it), extension rebuilt and installed from that tree.
- `verify_plan.py --base 297a6092a0 run` (Slices 5b–7, including 5a's Python tests): passed in 233 s — 2,373 card tests, 303 rules, 20 semantic conformance, engine lib selections, 504 Python tests.
- `cargo test --test conformance_tests` (3), `-p managym-cards --test catalog scryfall::` (12), `-p managym-engine --lib state_edit` (23): passed.
- `pytest tests/semantic/test_text_observation.py -k "label or every_observed_field"` (14), `tests/model/test_input_scales.py` (14, after the width update), `test_effect_vocabulary`/`test_admission`/`test_pinned_pilot`/`test_record_coverage` (44), `test_named_observation_layout`/`test_observation` (72): passed. Pinned pilot drift stays zero with 5a's retired token.
- `scripts/card_tests.py`: passed. `refresh_academy_fixtures.py`: five openings refreshed. `conformance.authored_match_parity verify` and `generate_authored_match_receipt --check`: passed.

## Author synergies and cross-card interaction checks

1. **Storied Dwarf shell (`Fíli` + `Bifur` + `Balin` + `Thorin` + `Kíli` + `Dáin` + `The Lonely Mountain`):** Casting Bifur as the 3rd historic permanent establishes enduring story immediately, doubling Bifur's own ETB trigger and Fíli's Dwarf creation; Thorin grants ward `{1}` once to Equipment creatures; Kíli equips `My Precious` or `Glamdring` for `{0}` once per turn while `Dwarven Mauler` discounts a second equip targeting itself.
2. **Draw-two & recruit shell (`The Queen of Dale` + `Bard the Bowman` + `Lakeshore Apothecary` + `Master's Councillors` + `Gleaming Splendor` + `Lake-town Toymaker`):** Opponent casting a noncreature spell triggers Queen of Dale's recruit draw (counting as draw #2 if you already drew once), triggering Bard, Apothecary, and Councillors after recruit finishes; Gleaming Splendor's two-player draw triggers your 2nd-draw payoffs and opponent's 2nd-draw Treasure simultaneously.
3. **Treasure & Dragon shell (`Smaug the Magnificent` + `Smaug, Wicked Worm` + `Desolation of Smaug` + `Uncover the Moon-Letters`):** Smaug, Wicked Worm creates tapped Treasures; cracking a Treasure to cast a noncreature spell triggers both Wicked Worm (Treasure-origin mana) and Uncover the Moon-Letters (actual mana spent); Desolation of Smaug clears non-Dragons and floats 4 Dragon-only mana to cast Smaug the Magnificent.
4. **Goblin/Elf mana & activation shell (`Bolg's Company` + `The Great Goblin` + `Woodland Weavemaster` + `Elrond, Moon-Reader` + `Stir Up Trouble`):** Activating Bolg's Company or Woodland Weavemaster during spell payment triggers Elrond once (queued until priority) while reserving sacrificed Goblins jointly against Stir Up Trouble; putting counters on a Goblin Orc Army triggers The Great Goblin once.
5. **Ferocious & extra-combat shell (`Desert Were-Worm` + `The Chief Warg` + `Nighthowl Pursuer` + `Wargling` + `Wilderland Scrounger` + `Nasty Little Rabbit`):** Removing the lone 4-power creature in response to triggers splits `ActiveIf` attacks (still resolve) from Nasty Little Rabbit's `intervening_if` (fizzles); Desert Were-Worm's Mountain bonus pushes total declared power to 12 for an extra combat without an extra main phase.
6. **Mill & graveyard-threshold shell (`The Master of Lake-town` + `Master's Councillors` + `Dreaded Bat-Cloud` + `Great Fierce Bee`):** Damage and `Desolation Prowler`'s 2-life payment both trigger Master of Lake-town's mill, filling graveyards to 7+ for Master's Councillors' `+2/+0` per qualifying graveyard and Master of Lake-town's death draw.
