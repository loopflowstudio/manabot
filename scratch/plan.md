# MTG-711 Plan — FIN 1: Core, Mana and Scheduled Effects

## Compress handoff

At `941ba3f14d`, fixed and activated mana share one cached output shape.
The witness reads the whole payment's remaining demand before trying sources
in the original order. The Scene multiplicity test builds floating tensors
in float64 while binding both scenes to one program table.

The focused Rust run passed all 226 selected tests in 10.5 seconds. It covered
122 mana tests, the layer binding and priority mana capture cases, all 62 FIN
card tests and the FIN board fixture. The native handoff checks passed in
the same run (3 conformance, 12 Scryfall and 24 state-edit tests).

The CPython 3.13 dev extension was rebuilt from the same commit. All 14
selected text-label and observed-field checks passed. The policy input scale,
game-state edit and Scene multiplicity suites passed all 52 tests.

## Cohort scope

Part of the *Final Fantasy* (`FIN`) closure (MTG-708, moved directly after HOB on 2026-12-04).
Reconciled on 2026-12-04 against `main` (`467329fd19`), `.lf/wave/coverage/research/standard-2026-11/sets/fin.jsonl`, `sets/fin.md`, `.lf/wave/coverage/review.jsonl`, Scryfall Oracle text + first-printing metadata, and the Phase, Forge, and XMage engines.

43 cards are FIN first printings (`reprint: false`), authored in `managym/cards/src/fin.rs` (which already holds 7 FIN cards: Cecil, Esper Origins, Fang, Relm's Sketching, Sazh's Chocobo, The Fire Crystal, Vanille) with directed behavior tests in `managym/cards/tests/cards/fin.rs`. **Wastes** is an *Oath of the Gatewatch* first printing (`ogw.wastes`, `9cc070d3-4b83-4684-9caf-063e5c473a77`), authored in `managym/cards/src/ogw.rs` with directed tests in `managym/cards/tests/cards/ogw.rs` (`n_r` test root) and indexed for FIN in `managym/cards/src/reprints.tsv`. `managym/cards/src/tokens.rs` adds two FIN tokens:
- `token.hero` — 1/1 colorless Hero creature token (`tfin.2`, `d0657ce1-bf75-4007-ac1b-0623eb263357`)
- `token.moogle` — 1/2 white Moogle creature token with lifelink (`tfin.11`, `295b78dc-b26d-4e92-8f75-916566c4db14`)

Existing `token.treasure` is reused for Undercity Dire Rat.

---

## Cohort audit (44 cards)

Every card was checked directly against `managym/state/src/`, `managym/src/flow/`, `managym/src/agent/`, `managym/src/format/`, `managym/cards/src/tokens.rs`, `managym/cards/src/fin.rs`, and `managym/cards/src/ogw.rs`.

### 1. Compose directly from today's native rules types (37) — built in Slices 6–7

- **White (5, Slice 6):**
  - **Coeurl** (`fin.coeurl`, `7604b534-5480-42fa-bc36-bbae730f8582`, oid `00d1596a-c3e2-4109-86da-388934a0c652`) — `{1}{W}, {T}` targeting `CardPredicate::creature().and_not(CardPredicate::card_type(CardType::Enchantment))` (reads effective layered characteristics, rejecting enchantment creatures like `Summon: Esper Maduin`) → `Effect::Tap`.
  - **The Crystal's Chosen** (`fin.the_crystals_chosen`, `d4df4373-0ee6-44e3-81c6-0881c070014c`, oid `df4ef2f8-2591-4be3-b905-4f9ff9c538ea`) — `Effect::create_tokens("token.hero", 4)` then `Effect::put_counters(ObjectSelector::each_you_control(CardPredicate::creature()), CounterKind::PlusOnePlusOne, 1)` (new Heroes receive counters).
  - **Dwarven Castle Guard** (`fin.dwarven_castle_guard`, `e17c0d27-e88d-4ba9-acbb-3f916cee3d7e`, oid `b51e0ae3-126b-4b7e-9dd1-818a5b8e512a`) — `TriggerCondition::dies(TriggerSubject::This)` → `Effect::create_tokens("token.hero", 1)`.
  - **Moogles' Valor** (`fin.moogles_valor`, `caa838a7-60a9-4791-af5b-194f7574c4c8`, oid `9627ed9a-5ade-412d-bf8d-f0705b1c9405`) — `Effect::create_tokens("token.moogle", ObjectSelector::each_you_control(CardPredicate::creature()).count())` then `Effect::until_end_of_turn(ObjectSelector::each_you_control(CardPredicate::creature()), Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])))`.
  - **Ultima** (`fin.ultima`, `39504a0e-f63f-4907-afd7-c4492f6b8a3b`, oid `c9a45c28-826e-4e6e-8adc-1368ea1af11a`) — `Effect::destroy(ObjectSelector::each(CardPredicate { card_types_any: vec![CardType::Artifact, CardType::Creature], ..Default::default() }))` then `Effect::EndTheTurn` (`resolution.rs:2786`, `decision.rs:1855`, `tick.rs:264`; Slice 2 ensures `TurnState::start_cleanup()` also clears `additional_end_steps`).
- **Blue (2, Slice 6):**
  - **Dragoon's Wyvern** (`fin.dragoons_wyvern`, `d92bce20-308e-4841-aaf8-8e20698292e7`, oid `f328012f-4696-47bb-ab43-247bdcb13f03`) — `Keyword::Flying` + `Ability::enters(vec![Effect::create_tokens("token.hero", 1)])`.
  - **Magic Damper** (`fin.magic_damper`, `44921b2e-5938-4f63-92b9-0b719a2f8c68`, oid `ada82f93-dc93-4a95-a13f-42b5942b3413`) — `Effect::TargetClause` over `TargetSpec::creature_you_control()` applying `+1/+1` + `Keyword::Hexproof` until EOT then `Effect::Untap` (stun-counter untap replacement preserves the already-applied continuous effects).
- **Black (6, Slice 6):**
  - **Hecteyes** (`fin.hecteyes`, `8680d052-c07b-4d9b-bda9-b5f69f44f424`, oid `7a11b4ed-430d-4ef8-b0c1-6a022f12448c`) — `Ability::enters(vec![Effect::for_player(PlayerSelector::EachOpponent, vec![Effect::discard(1)])])`.
  - **Malboro** (`fin.malboro`, `e46d8048-03ce-4e07-ba24-f41ba6140a4e`, oid `6804e329-800b-4aa4-9a00-b9a1f4b9537b`) — `Ability::enters(vec![Effect::for_player(PlayerSelector::EachOpponent, vec![Effect::discard(1), Effect::lose_life(2), Effect::exile(ObjectSelector::LibraryTop(Box::new(3.into())))])])` + `ActivatedAbilityDefinition::typecycling(ManaCost::parse("{2}"), CardPredicate::subtype("Swamp"))`.
  - **Overkill** (`fin.overkill`, `ae075e71-d33d-4d6c-b4a5-0b47dd6fd196`, oid `571cb4b6-b4e5-40a2-a970-42c1ab65c8a9`) — `Effect::until_end_of_turn(ObjectSelector::Target(TargetSpec::creature()), Modification::pump(0, -9999))`. `Modification::ModifyPt`, `Characteristics`, `CharacteristicsData`, `TokenWriter`, `SharedEffectData`, and `observation_encoder.rs` all carry full signed `i32` / `f32 / 10.0`; directed tests verify exact `-9999` across execution, CR 704.5f lethal toughness on indestructible creatures, learning tokens, and v11 tensors.
  - **Sephiroth's Intervention** (`fin.sephiroths_intervention`, `cf7df82f-937a-443f-813f-2bcc6944c5c0`, oid `94ac2990-58a5-43d4-bdac-ec2f6daf0b51`) — `Effect::destroy(ObjectSelector::Target(TargetSpec::creature()))` + `Effect::gain_life(2)`.
  - **Shinra Reinforcements** (`fin.shinra_reinforcements`, `7367b257-1a8c-4593-a307-7116e36e0342`, oid `6cfe63ac-3581-461b-8ed3-3e231851e3f8`) — `Ability::enters` → `Effect::MillCards { player: None, count: 3.into(), target: None }` + `Effect::gain_life(3)`.
  - **Undercity Dire Rat** (`fin.undercity_dire_rat`, `274788f4-fbf3-4a15-bdc0-f513a2fde30d`, oid `f09811d0-c5da-4061-aaa7-835ccee3b05a`) — `TriggerCondition::dies(TriggerSubject::This)` → `Effect::create_tokens("token.treasure", 1)`.
- **Red (2, Slice 6):**
  - **Hill Gigas** (`fin.hill_gigas`, `2a8b3e1e-5c10-4360-ac1c-83b2e026278c`, oid `137594f7-2422-461b-a3ae-7ce3c135e0c7`) — `Trample`, `Haste` + `typecycling("{2}", subtype("Mountain"))`.
  - **Sabotender** (`fin.sabotender`, `12df1295-8b08-4c8e-bac9-55b4f514c0be`, oid `65385311-1158-4e94-892a-683997706ca8`) — `Reach` + landfall `EntersTheBattlefield { subject: you_control(Land) }` → `Effect::deal_damage(1, ObjectSelector::EachOpponent)` (or player damage to `PlayerSelector::EachOpponent`).
- **Green (4, Slice 6):**
  - **Balamb T-Rexaur** (`fin.balamb_t_rexaur`, `e5857b1b-73bc-458e-b26b-7ed8bef785f3`, oid `3f678f76-3863-4ab5-a4fd-9b76a282b1a8`) — `Trample` + `Ability::enters` gain 3 life + `typecycling("{2}", subtype("Forest"))`.
  - **Blitzball Shot** (`fin.blitzball_shot`, `ec8ab637-3d7d-4712-9f83-8920f808f715`, oid `c99779b7-a271-416e-bdc2-0f9ba6ceb144`) — `Effect::pump_and_grant_until_end_of_turn(ObjectSelector::Target(TargetSpec::creature()), 3, 3, Keyword::Trample)`.
  - **Goobbue Gardener** (`fin.goobbue_gardener`, `b7c3544a-5dd5-423e-8a40-ac4803db8adc`, oid `b5c64331-2ba5-43ad-b77c-979875cc39e3`) — 1/3 Plant Beast with `ManaAbility { mana: Mana::parse("G") }`.
  - **A Realm Reborn** (`fin.a_realm_reborn`, `d1af74e4-38d5-44b5-85e1-4d13f6970453`, oid `fd230ab5-874e-4827-9b5c-6d39d079cee6`) — `StaticAbility::continuous(StaticScope::OtherYouControl(CardPredicate::default()), None, vec![Modification::GrantActivated(Box::new(tap_any_color))])`. `flow/mana.rs:3661` already checks `restricted_by_summoning_sickness()` on effective characteristics, letting newly entered noncreature permanents tap immediately while blocking summoning-sick creatures without haste.
- **Artifacts (4, Slice 7):**
  - **Instant Ramen** (`fin.instant_ramen`, `ef7011f4-fc08-4b15-973d-d15357cbe744`, oid `2283e409-c6c7-4de9-899b-2b3caea5f35e`) — `Flash`, subtype `Food`, `Ability::enters` draw 1, and `{2}, {T}, Sacrifice this`: gain 3 life.
  - **Iron Giant** (`fin.iron_giant`, `e48cf6d5-4d32-4b66-80be-3495ecd3e906`, oid `325b4288-fe1b-4e29-ae13-72924b4db3dd`) — `{7}` 6/6 Artifact Creature — Demon with `Reach`, `Vigilance`, `Trample`.
  - **PuPu UFO** (`fin.pupu_ufo`, `989b52f7-d8a5-4488-9a5d-f14a1d48686d`, oid `b1412eda-e3a4-41b2-932e-795a0ba0f7f8`) — `Flying`; `{T}`: `Effect::select_cards(ObjectSelector::Zone(ZoneType::Hand), CardPredicate::card_type(CardType::Land), 0, 1.into(), vec![Effect::put_onto_battlefield(ObjectSelector::Selected, false)], vec![])`; `{3}`: `Effect::until_end_of_turn(ObjectSelector::This, Modification::SetBasePt { power: Some(ObjectSelector::each_you_control(CardPredicate::subtype("Town")).count()), toughness: None })` (locks Town count at resolution per CR 608.2h and leaves base toughness 4 intact).
  - **Ring of the Lucii** (`fin.ring_of_the_lucii`, `75761f1e-9449-4c58-8265-8abac71dafc1`, oid `d37e595f-afe7-4ad9-87db-b9ceb3f435e8`) — Legendary Artifact with `ManaAbility { mana: Mana::parse("CC") }` and `{2}, {T}, Pay 1 life: Tap target nonland permanent`.
- **Lands (14, Slice 7):**
  - **Adventurer's Inn** (`fin.adventurers_inn`, `f0da2ee1-986e-4cbf-92eb-d96fdb572ca5`, oid `232bd88c-ecdb-43dd-b34a-d381cb3bedf2`) — `Land — Town`, `Ability::enters` gain 2 life, `ManaAbility { mana: Mana::parse("C") }`.
  - **10 Tapped Dual Towns** (via shared `fin_tapped_dual_town` helper: `Land — Town`, `ReplacementEffect::EntersTapped`, single modal `{T}: Add {C1} or {C2}`):
    - **Baron, Airship Kingdom** (`fin.baron_airship_kingdom`, `6e4bf840-802d-47d5-bffd-8ba495e19cf6`, oid `cc710da0-5a2e-4bc4-8fdd-d90e7bc1f224`, `U`/`R`)
    - **Gohn, Town of Ruin** (`fin.gohn_town_of_ruin`, `99582781-613e-4a33-aec7-7569b4a961aa`, oid `13fbd525-c9ee-4bd6-b269-94fb264024b6`, `B`/`G`)
    - **Gongaga, Reactor Town** (`fin.gongaga_reactor_town`, `7beccfa6-3e4b-4460-954e-870cb39e462d`, oid `ac4e1818-4873-4143-9b99-46f205d006d9`, `R`/`G`)
    - **Guadosalam, Farplane Gateway** (`fin.guadosalam_farplane_gateway`, `dfcbc131-fd50-4908-b539-c8e52bb70c58`, oid `849c97e4-df15-4ecb-bdf8-283bb497d90c`, `G`/`U`)
    - **Insomnia, Crown City** (`fin.insomnia_crown_city`, `07fca511-a65c-4779-82c0-9215b0dcd068`, oid `b7140f72-91b6-4be4-8d71-c019e64c2351`, `W`/`B`)
    - **Rabanastre, Royal City** (`fin.rabanastre_royal_city`, `c44c9bbe-f4c6-41cf-b3c3-b943f4011bc1`, oid `bd39e333-b0b8-4a85-8645-d77f4a3941db`, `R`/`W`)
    - **Sharlayan, Nation of Scholars** (`fin.sharlayan_nation_of_scholars`, `7a745b5e-cdb8-4d05-ac5c-87be69536da6`, oid `564bdbdd-8392-4ee1-a132-1a17a67b2110`, `W`/`U`)
    - **Treno, Dark City** (`fin.treno_dark_city`, `f6285535-bc44-4274-a886-b14d7c7aaba8`, oid `6d5bb714-1bf4-4f75-9ea8-bdbd18b0425b`, `U`/`B`)
    - **Vector, Imperial Capital** (`fin.vector_imperial_capital`, `10e5648e-4884-41e3-95f8-c76f6bca01e2`, oid `8dcba63c-4701-4dc9-81f5-ca8e8933a3ba`, `B`/`R`)
    - **Windurst, Federation Center** (`fin.windurst_federation_center`, `c74024bd-b383-468d-9cf5-d112a29f6457`, oid `e198126a-f280-47f7-8bd0-3dc9f5ff05a0`, `G`/`W`)
  - **Capital City** (`fin.capital_city`, `f73ce8ec-c916-48eb-ae20-c0d6d03d7145`, oid `2c96ab90-155b-4bf4-acc9-65a2f0cd3189`) — `Land — Town`, `ManaAbility { mana: Mana::parse("C") }`, `{1}, {T}: Effect::any_color_mana()`, and `Cycling {2}` (`ActivatedAbilityDefinition::cycling(ManaCost::parse("{2}"))`).
  - **Crossroads Village** (`fin.crossroads_village`, `64db46d4-f91f-49cc-971c-b8e19f0c4ea9`, oid `b26cfeb0-7bbe-4d93-8eed-e832f175a80c`) — `Land — Town`, `EntersTapped`, `AsEntersChoose { kind: EntryChoiceKind::Color, look_at_opponent_hand: false }`, and `{T}: AddOneColorManaValue { amount: 1.into(), chosen_color: true, .. }` (same pattern as `fra.room_of_refuge`).
  - **Wastes** (`ogw.wastes`, `9cc070d3-4b83-4684-9caf-063e5c473a77`, oid `05d24b0c-904a-46b6-b42a-96a4d91a0dd4`, authored in `managym/cards/src/ogw.rs`) — `supertypes: vec!["basic".into()]`, `types: CardTypes::new([CardType::Land])`, empty `subtypes`, printed `ManaAbility { mana: Mana::parse("C") }`. Matches `CardPredicate::basic_land()`, contributes 0 to `ObjectProperty::BasicLandTypes`, loses `{T}: Add {C}` under `LoseAllAbilities`, is excluded from `format::basics()` (MTR 7.3 basic land station = non-snow basics with a basic land type), and remains in `format`'s `unlimited` mask for Constructed copy limits when legal in the format (CR 100.2a; repaired in Slice 10).

### 2. Waiting on a small shared primitive (7) — built in Slices 1–5

- **Slice 1 (1):** **Vivi Ornitier** (`fin.vivi_ornitier`, `ecc1027a-8c07-44a0-bdde-fa2844cff694`, oid `0452be2a-e97a-4269-a9e3-b616265ecb2e`) — `Effect::AddManaCombination`, analytic `ManaChoices::Combination`, and bounded sequential `Decision::ManaCombination`.
- **Slice 2 (2):** **Y'shtola Rhul** (`fin.yshtola_rhul`, `aef218fa-13a4-4653-95d6-6b3ef1b33a92`, oid `a6a7bf77-0560-4572-a826-3bc9df1f78d1`), **Genji Glove** (`fin.genji_glove`, `f724dde1-84b0-4e3b-a9b8-44cd22bb9f79`, oid `8242cd78-6675-43b5-8924-0a88c3aa6f76`) — `Effect::AdditionalEndStep`, `TurnOccurrence` + `Condition::FirstOfTurn(TurnOccurrence)`, `PlayerTurnHistory.{combat_phases, end_steps}` and `TurnState.additional_end_steps` (built `1fb83b2f6d`).
- **Slice 3 (1):** **Balthier and Fran** (`fin.balthier_and_fran`, `afcaed7d-7ea3-4f2a-a7f5-ee3315226369`, oid `570cb560-c246-4652-b230-ab34f966c78a`) — `TurnState.crewed_this_turn`, `SourceRelation::CrewedBySourceThisTurn`, and `relations` row kind 12.
- **Slice 4 (2, includes unification):** **Cargo Ship** (`fin.cargo_ship`, `932b865c-bfe7-4bb7-82e9-2403cf0e0522`, oid `93e336e3-2be7-4581-8ab3-9bea422d81c3`), **Freya Crescent** (`fin.freya_crescent`, `9921f646-e893-44db-ac89-0633c1009788`, oid `7e3085d8-9d46-41e0-ad9d-54c44d9ef267`) — unify `SpendingObject.creature: bool` into `SpendingObject.types: CardTypes`, add `SpendingContext::Activate.equip: bool`, `SpendPredicate::ActivateCardType(CardType)`, and `SpendPredicate::ActivateEquip`.
- **Slice 5 (1):** **Blitzball** (`fin.blitzball`, `92f4ad73-42bf-45c0-8bb6-0b44043c81ef`, oid `75719f87-ce1a-40d6-ac5a-5ebf0c936c84`) — `Condition::DealtCombatDamageBy { who: Actor, source: CardPredicate }`, damage-time `Arc<Characteristics>` snapshot in `DamageHistory`, and `relations` row kind 13.

### 3. Waiting on an authority another Task owns (0)

None. Every card in MTG-711 builds cleanly on today's engine plus Slices 1–5.

---

## Shared mechanisms

### 1. Variable multi-color combination mana ability (CR 605.1a, CR 605.3b, CR 106.1, CR 602.2)

- **Owner:** `managym/state/src/ability.rs` (`Effect::AddManaCombination { amount: EffectValue, colors: Vec<Color>, restriction: Option<ManaRestriction> }`), `managym/state/src/card.rs` (`is_mana_output`, `has_dynamic_mana_output`), `managym/src/flow/layers.rs` (read-dependency tracking for `amount`), `managym/src/flow/mana.rs` (`ManaChoices::Combination`, `PaymentModel` witness solver, `complete_mana_output`), and `managym/src/flow/decision.rs` / `action.rs` (`Decision::ManaCombination`).
- **Wire & observation shape:** `Effect::AddManaCombination` serializes into catalog tokens, `ability_description.rs`, `record_vocabulary.rs`, and `observability.rs` (witness bound to `fin.vivi_ornitier`). `Decision::ManaCombination` projects through the existing `ActionSpaceKind::Modal` / `Action::ChooseMode` surface, emitting existing `ManaOutput` relation rows (kind 6) for each offered unit/remainder action and recording remaining count/colors in `continuation.rs` — zero new `ActionSpaceKind`, zero new v11 columns, zero pinned-pilot drift.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/types/mana.rs` (`ManaPip::CombinationOfColors` line 127, `ProductionOverride::Combination` line 273) and `crates/engine/src/game/mana_abilities.rs` (`ManaProduction::AnyCombination` lines 1305, 1716, 1983; regressions at lines 9913, 15864–15960) emit a single `ManaChoicePrompt::AnyCombination { count, options }` accepting a flat `ManaChoice::Combination(Vec<ManaType>)` vector.
  - **Forge:** `forge-gui/res/cardsfolder/v/vivi_ornitier.txt` (`A:AB$ Mana | PlayerTurn$ True | ActivationLimit$ 1 | Cost$ 0 | Produced$ Combo U R | Amount$ X` with `SVar:X:Count$CardPower`) models the output as a variable-quantity `Combo U R` mana ability evaluated from `Count$CardPower`.
  - **XMage:** `Mage.Sets/src/mage/cards/v/ViviOrnitier.java` (`ViviOrnitierManaAbility`, `AddManaInAnyCombinationEffect(SourcePermanentPowerValue.NOT_NEGATIVE, ..., U, R)` with `MyTurnCondition.instance` and `maxActivationsPerTurn = 1`) and `Mage.Tests/src/test/java/org/mage/test/cards/single/fin/ViviOrnitierTest.java` (`test_NoPower` verifies 0-power Vivi cannot make `Lightning Bolt` castable; `test_2Power` pumps Vivi to 2/5, casts `Incinerate` via Vivi choosing `U=0, R=2`, confirms postcombat `Lightning Bolt` is uncastable because the once-each-turn use is spent, and asserts Vivi ends at 3/6 with opponent at 16 life).
- **Built (Slice 1):** X finalizes to explicit `Mana` modes like `AddOneColorManaValue` (see Slice 1 line); the design below is the deferred alternative.
- **Original choice for managym:** Never materialize `X + 1` (or for 5 colors, $\binom{X+4}{4}$) flat `Mana` combinations into `ActionSpace` or `PaymentModel`:
  1. Make `ManaChoices` in `flow/mana.rs` a two-arm enum (`Explicit(Arc<[Mana]>)` for existing fixed/modal abilities; `Combination { count: u8, colors: ManaTypeSet, class: ManaClass }` for `AddManaCombination`), giving O(1) memory, O(1) `optimistic_supply`, and O(1) `max_net`. In `PaymentModel::witness`, try the greedy pip-matching split first (covering unmet colored pips in `colors` before allocating remainder) so typical spell payments succeed on the first branch, falling back to canonical non-decreasing splits only if hybrid/multi-obligation costs need another split.
  2. For player choices, use `Decision::ManaCombination` with non-decreasing color cursor `cursor`: at each step, offer each color `c` in `colors[cursor..last]` as "Add 1 `{c}`" (decrementing `remaining`) and the final color `colors[last]` as "Add `remaining` `{last}`" (finishing immediately). Width is strictly `<= colors.len()` (at most 2 for Vivi, at most 5 for all colors), never exceeds 64 action slots even at huge power, eliminates duplicate permutations (`UR` vs `RU`), and under `skip_trivial` automatically skips forced splits during spell payment (e.g., 0 decisions to pay `{U}{R}` with a 2-power Vivi; 1 binary decision to pay `{1}{R}` with a 2-power Vivi).
  3. Clamp negative power to 0 (`amount.max(0).min(u8::MAX)`). At `X = 0`, `PaymentModel` sees `max_net() == 0` (matching `ViviOrnitierTest::test_NoPower`), while activating directly at priority (with `allow_priority_floats`) adds 0 mana immediately, consumes `once_each_turn`, and emits `GameEvent::AbilityActivated`.
- **Affected workload:** `PaymentModel` spell affordability and `Decision::ManaCombination` offer filtering when Vivi is pumped to large power alongside multiple lands/spells. Linked stress shape: [`vivi-high-power-payment`](#stress-shapes).
- **Directed Rust test:** `fin::vivi_ornitier_zero_power_blocked_two_power_pays_once_and_noncreature_triggers` — reproduces XMage's `ViviOrnitierTest` (`test_NoPower` + `test_2Power`): 0/3 Vivi cannot cast `Lightning Bolt`; pumped to 2/5 it casts `Lightning Bolt` (`{R}`), `Incinerate`-equivalent (`{1}{R}` choosing `{R}{R}` or `{U}{R}`), or `{U}{R}` (skipping forced split under `skip_trivial`), grows to 3/6 and pings opponent for 1 on cast, cannot activate a second time that turn or on the opponent's turn, and handles high power (e.g., 16) with action width `<= 2`.

### 2. Turn-schedule phase/step occurrence ordinals and additional end steps (CR 500.8, CR 500.9, CR 500.11, CR 513.1, CR 603.4, CR 725.1d)

- **Owner:** `managym/state/src/ability.rs` (`Effect::AdditionalEndStep`, `TurnOccurrence { CombatPhase, EndStep }`, `Condition::FirstOfTurn(TurnOccurrence)`), `managym/src/flow/turn.rs` (`TurnState.{combat_phases_this_turn: u8, end_steps_this_turn: u8, additional_end_steps: u8}`, `next_step_position`, `advance_step_position`, `start_cleanup`, `public_schedule`), `managym/src/flow/tick.rs` (`on_step_start`, `step_after_passes`), `managym/src/flow/resolution.rs`, `managym/src/flow/statics.rs`, `managym/src/state/hash.rs`, and `managym/src/flow/interchangeable.rs`.
- **Wire & observation shape:**
  - `PlayerData.additional_end_steps: u32` (`skip_serializing_if = "is_zero"`, on the active player's row alongside `additional_combats`), append-only v11 column `player::ADDITIONAL_END_STEPS` (`ValueLayout::COUNT`, index 79).
  - `PlayerTurnHistory.combat_phases: u32` and `PlayerTurnHistory.end_steps: u32` (populated on the active player's turn history as each combat phase / end step begins, `skip_serializing_if = "is_zero"`), append-only v11 columns `turn_state::COMBAT_PHASES` (31) and `turn_state::END_STEPS` (32), updated in all six `protocol/*.schema.json` files, `ScheduleView.additional_end_steps: u32` (`experience.rs`), `text_observation.py`, `test_input_scales.py`, `test_observation_batch_archive.py`, and `public_api.json`.
  - `Effect::AdditionalEndStep` and `Condition::FirstOfTurn` serialize into catalog tokens, `ability_description.rs`, `record_vocabulary.rs`, and `observability.rs` (witnesses bound to `fin.yshtola_rhul` and `fin.genji_glove`).
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/turns.rs` (`first_phase_of_turn_has_ended` lines 107–120 reads `steps_started_this_turn.count(first_step)` so skipped phases never count per CR 500.11; `ScheduledSuccessor::plan` lines 151–210 queues added steps ahead of added phases in LIFO order; regressions `cr_500_8_aurelia_extra_combat_does_not_skip_first_combat_steps` line 8143, `first_phase_of_turn_has_ended_reads_the_step_tally` line 11678, `first_combat_phase_only_latch` line 15680).
  - **Forge:** `forge-gui/res/cardsfolder/y/yshtola_rhul.txt` (`DB$ AddPhase | ExtraPhase$ End of Turn | AfterPhase$ End of Turn | ConditionCheckSVar$ X` where `X:Count$FinishedEndOfTurnsThisTurn < 1`), `g/genji_glove.txt` (`FirstCombat$ True`), and `forge-game/src/main/java/forge/game/phase/PhaseHandler.java` (`extraPhases` stack cleared on `EndTurn` at line 1434, `isFirstCombat()` line 1099).
  - **XMage:** `Mage.Sets/src/mage/cards/y/YshtolaRhul.java` (`game.getTurn().getPhase(TurnPhase.END).getCount() == 0` -> `TurnMod.withExtraPhase(TurnPhase.END)`), `g/GenjiGlove.java` + `Mage/src/main/java/mage/abilities/condition/common/FirstCombatPhaseCondition.java` (`getPhase(TurnPhase.COMBAT).getCount() == 0`).
- **Choice for managym:** Store `combat_phases_this_turn: u8`, `end_steps_this_turn: u8`, and `additional_end_steps: u8` inline on `TurnState` (3 bytes, fits inside existing alignment padding, zero `size_of::<GameState>()` growth, zero heap allocation). Increment `combat_phases_this_turn` (and active player's `history.combat_phases`) in `on_step_start(StepKind::BeginningOfCombat)` and `end_steps_this_turn` (and `history.end_steps`) in `on_step_start(StepKind::End)` — matching CR 500.11 so skipped phases/steps never increment the count. `Condition::FirstOfTurn(CombatPhase)` checks `current_phase_kind() == PhaseKind::Combat && combat_phases_this_turn == 1`; `Condition::FirstOfTurn(EndStep)` checks `current_step_kind() == StepKind::End && end_steps_this_turn == 1`. In `next_step_position()`, when leaving `StepKind::End` with `additional_end_steps > 0`, loop back to `(PhaseKind::Ending, 0)` and decrement `additional_end_steps` in `advance_step_position()` (so delayed `DelayedTriggerEvent::EndStep` triggers created during the first end step fire automatically at the start of the additional end step!). Clear `additional_end_steps = 0` inside `TurnState::start_cleanup()` so `Effect::EndTheTurn` (`Ultima`) skips scheduled extra end steps per CR 725.1d.
- **Affected workload:** Step advancement, end-step trigger placement (including delayed triggers), and combat trigger intervening-if checks; O(1) integer checks on every step. Linked stress shape: [`yshtola-end-steps-and-genji-combats`](#stress-shapes).
- **Directed Rust tests:**
  - `fin::yshtola_rhul_blinks_and_adds_one_extra_end_step_firing_delayed_triggers_and_fizzles_on_illegal_target` — Y'shtola blinks a creature (and in a second case blinks herself) on end step 1, schedules exactly one additional end step (firing a delayed end-step trigger created during end step 1), blinks again on end step 2 without adding a 3rd end step; removing the target in response fizzles the trigger and adds no extra end step; `Ultima` / `EndTheTurn` clears a scheduled additional end step.
  - `fin::genji_glove_grants_double_strike_untaps_and_adds_one_extra_combat_only_in_first_combat` — equipped creature deals first-strike + regular combat damage, untaps on attack in combat 1 and schedules one extra combat (no extra main phase); attacking in combat 2 does not re-trigger (intervening-if fails); unequipping Genji Glove in response to the trigger still untaps the attacking creature via `Triggering` and adds the extra combat.

### 3. Turn crew provenance (CR 702.122a, CR 702.122d, CR 400.7)

- **Owner:** `managym/src/flow/turn.rs` (`TurnState.crewed_this_turn: Vec<(ObjectId, ObjectId)>`, `record_crew`, `was_crewed_by_this_turn`), `managym/src/flow/decision.rs` (record alongside `GameEvent::Crews` at line 1934), `managym/state/src/predicate.rs` (`SourceRelation::CrewedBySourceThisTurn`), `managym/src/state/hash.rs` (`CanonicalTurn`), `managym/src/flow/interchangeable.rs` (`walk_turn_state`), and `managym/src/agent/observation.rs` / `observation_layout.rs` / `observation_encoder.rs`.
- **Wire & observation shape:** `Observation.crewed_this_turn: Vec<(i32, i32)>` (`skip_serializing_if = "Vec::is_empty"`), encoded as append-only `relations` row kind `12` (`"Crewed this turn: source is the crewer permanent row, reference is the crewed Vehicle permanent row"`, mirroring kind `11` `"Damage this turn"` in `observation_layout.rs:1106` — zero new fixed columns, archive-compatible), plus LLM text in `text_observation.py` / `ability_description.rs` and exhaustive witness in `observability.rs`.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/crew_payment.rs` (`CrewHistoryPair { crewer: ObjectIncarnationRef, vehicle: ObjectIncarnationRef }` lines 19–28, stored on `GameState::crew_history_this_turn`, explicitly pinning both ends to exact battlefield incarnations per CR 400.7) and `crates/engine/src/game/engine_crew_tests.rs`.
  - **Forge:** `forge-gui/res/cardsfolder/b/balthier_and_fran.txt` (`T:Mode$ Attacks | ValidCard$ Vehicle.CrewedBySourceThisTurn | FirstCombat$ True | Execute$ TrigAddCombat`, `AB$ AddPhase | Cost$ 1 R G | ExtraPhase$ Combat | AfterPhase$ EndCombat`).
  - **XMage:** `Mage.Sets/src/mage/cards/b/BalthierAndFran.java` + `Mage/src/main/java/mage/watchers/common/CrewedVehicleWatcher.java` (records `CREWED_VEHICLE` `(vehicle, crewer)` `MageObjectReference` pairs per turn, cleared at turn end; `BalthierAndFranPredicate` checks `CrewedVehicleWatcher.checkIfCrewedThisTurn` against the live source).
- **Choice for managym:** Record sorted, deduplicated `(crewer_object, vehicle_object)` exact `ObjectId` pairs in `TurnState.crewed_this_turn` (24 bytes inline, empty `Vec` allocates nothing, cleared at turn end alongside `attacks_this_turn` and `damage_pairs`). Record at crew activation commit (`decision.rs:1934`) so CR 702.122d holds even if the crew ability is countered and the Vehicle is later animated another way. Evaluate `SourceRelation::CrewedBySourceThisTurn` via `PredicateSource` against `(source_object, candidate_object)` so blinking either Balthier and Fran or the Vehicle mints a new `ObjectId` that does not match (CR 400.7). Mark both `ObjectId`s in `interchangeable.rs::walk_turn_state` so a Vehicle crewed by Balthier and Fran never folds with an identical Vehicle crewed by another creature.
- **Affected workload:** Attack trigger matching and `interchangeable.rs` folding on Vehicle boards with Balthier and Fran; O(log K) lookup over K crew events this turn (usually 0). Linked stress shape: [`balthier-fran-vehicles-and-crew`](#stress-shapes).
- **Directed Rust test:** `fin::balthier_and_fran_buffs_vehicles_tracks_exact_crew_incarnations_and_pays_for_extra_combats` — Balthier and Fran grants `+1/+1`, reach, and vigilance to Vehicles; crewing `Cargo Ship` with another creature does not trigger; crewing two `Cargo Ship`s with Balthier and Fran (untapping via `Magic Damper`) and attacking in combat 1 fires two triggers (`Per::Object`), allowing optional `{1}{R}{G}` payment on each for stacked extra combats; blinking Balthier and Fran (e.g., with `Y'shtola Rhul`) or the Vehicle invalidates the crew link (CR 400.7); attacking in combat 2 fails the intervening-if.

### 4. Typed activation spending predicates and `SpendingObject` unification (CR 106.6, CR 601.2h, CR 602.2b, CR 702.6a)

- **Owner:** `managym/state/src/mana.rs` (`SpendingObject.types: CardTypes`, `SpendingContext::Activate { zone, source, equip }`, `SpendPredicate::ActivateCardType(CardType)`, `SpendPredicate::ActivateEquip`, `ManaRestriction::describe`), `managym/src/flow/layers.rs` (`finish_object`, `assert_finished`), `managym/src/flow/play.rs` (off-battlefield activation pricing), `managym/src/agent/record_vocabulary.rs`, and `managym/cards/tests/cards/observability.rs`.
- **Unification:** Delete `SpendingObject.creature: bool` and replace it with `SpendingObject.types: CardTypes` (a single compact bitset), unifying `ActivateCreatureSubtype` (`source.types.is_creature()`) and `ActivateCardType(CardType)` (`source.types.contains(*kind)`) on one snapshot field without adding a parallel boolean per card type. Keep all activated abilities of one permanent sharing a single `Arc<SpendingObject>` in `layers.rs::finish_object`, varying only `equip: ability.equip` on `SpendingContext::Activate`.
- **Wire & observation shape:** `SpendingContext` is internal pricing state (never in viewer `Observation`). Pooled mana carrying `ActivateCardType` or `ActivateEquip` routes automatically into `PlayerData.pooled_mana_classes` (`observation.rs:1578`) as `EffectProgram` fact rows with human-readable `ManaRestriction::describe()` LLM text (`"abilities of artifact sources"`, `"equip abilities"`) — zero new v11 columns, zero pinned-pilot drift.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/types/mana.rs` (`ManaRestriction::OnlyForTypeSpellsOrAbilities` line 324, `ManaRestriction::OnlyForTaggedActivation(AbilityTag::Equip)` lines 326 & 498, `PaymentContext::Activation { source_types, source_subtypes, ability_tag, .. }` line 1609; regression `spend_for_enforces_activation_color_constraint_for_both_passes` line 1606).
  - **Forge:** `forge-gui/res/cardsfolder/c/cargo_ship.txt` (`RestrictValid$ Spell.Artifact,Activated.Artifact`) and `f/freya_crescent.txt` (`RestrictValid$ Spell.Equipment,Activated.Equip`).
  - **XMage:** `Mage.Sets/src/mage/cards/c/CargoShip.java` (`CargoShipCondition`: `object.isArtifact(game) && !source.isActivated()`, rejecting triggered/resolution costs) and `f/FreyaCrescent.java` (`FreyaCrescentCondition`: `source instanceof EquipAbility` or Equipment `SpellAbility`, rejecting non-equip activations on Equipment and resolution costs).
- **Choice for managym:** Reuse `ActivatedAbilityDefinition.equip: bool` (landed in HOB 3) to populate `SpendingContext::Activate.equip`, and add `SpendPredicate::ActivateCardType(CardType)` and `SpendPredicate::ActivateEquip` alongside existing `CastSpell(CardPredicate)` and `CastSubtype(String)`. `SpendingContext::Resolving` continues to reject all `ManaRestriction::Only` automatically (matching XMage's `!source.isActivated()` guard against ward / "unless pays"). Update `layers.rs::finish_object` and `play.rs:2844` so off-battlefield artifact activations (e.g., cycling an artifact from hand) also populate `source.types` accurately.
- **Affected workload:** `layers.rs::finish_object` (runs once per dirty permanent; `CardTypes` comparison is a single integer compare) and `PaymentModel` purpose-mask projection on boards with Cargo Ship / Freya Crescent plus mixed artifact/Equipment spells and activations. Linked stress shape: [`cargo-freya-restricted-mana-pricing`](#stress-shapes).
- **Directed Rust tests:**
  - `fin::cargo_ship_mana_pays_artifact_spells_and_artifact_activations_only_and_crews_fully` — Cargo Ship `{C}` pays for casting an artifact spell, activating `Ring of the Lucii` / `PuPu UFO` / `Genji Glove` equip / an animated artifact's ability, and rejects nonartifact spells, nonartifact creature activations, and resolution payments (ward); Crew 1 offers full crewing choices.
  - `fin::freya_crescent_flying_own_turn_only_and_mana_pays_equipment_and_equip_only` — Freya has flying on your turn and loses it on opponent's turn; `{R}` pays to cast `Genji Glove` or pay `Equip {3}` (generic pip), and rejects non-Equipment artifacts, non-equip activated abilities on an Equipment, non-Equipment spells, and resolution payments.

### 5. Turn combat damage to a player by a matching creature (CR 510.2, CR 602.2, CR 608.2h, CR 400.7)

- **Owner:** `managym/state/src/ability.rs` (`Condition::DealtCombatDamageBy { who: Actor, source: CardPredicate }`), `managym/src/flow/turn.rs` (`DamageHistory`), `managym/src/flow/damage.rs` (capture damage-time `Arc<Characteristics>` at line 149), `managym/src/flow/statics.rs` (`check_condition`), `managym/src/flow/layers.rs` (`self.state.history = true`), `managym/src/state/hash.rs`, and `managym/src/agent/observation.rs` / `observation_layout.rs` / `observation_encoder.rs`.
- **Wire & observation shape:** `Condition::DealtCombatDamageBy` serializes into catalog tokens, `ability_description.rs`, `record_vocabulary.rs`, and `observability.rs` (witness bound to `fin.blitzball`). Record player combat hits in `Observation.combat_damage_players: Vec<CombatPlayerDamageData>` (`skip_serializing_if = "Vec::is_empty"`), encoded as append-only `relations` row kind `13` (`"Combat damage to player this turn: source is the live permanent if present, reference_definition is the source's definition, reference_player is the damaged seat, flags record legendary/creature status at damage time"` — zero new fixed columns, archive-compatible), plus LLM text in `text_observation.py`.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/combat_damage.rs` records `PerPlayerCombatDamage` and emits combat-damage batch events; no `Blitzball`-equivalent predicate-filtered combat-damage-by-source condition found in `crates/engine/src/game/ledger.rs` or `conditions.rs`.
  - **Forge:** `forge-gui/res/cardsfolder/b/blitzball.txt` (`CheckSVar$ X`, `SVar:X:PlayerCountRegisteredOpponents$HasPropertywasDealtCombatDamageThisTurnBy Creature.Legendary GE1`).
  - **XMage:** `Mage.Sets/src/mage/cards/b/Blitzball.java` (`BlitzballWatcher` watches `DAMAGED_PLAYER` with `isCombatDamage()`, checking `permanent.isLegendary(game) && permanent.isCreature(game)` at the moment of combat damage and recording the damaged player's opponents in a per-turn set).
- **Choice for managym:** Extend `DamageHistory` in `turn.rs` with a cold `Option<Box<Vec<CombatPlayerHitSnapshot>>>` (empty on non-combat-hit turns; zero `size_of::<GameState>()` growth when folded into `DamageHistory`'s boxed/vec payload, cleared on new turn). When `damage.rs:143` applies positive combat damage from `source` to `player`, clone the already-cached `Arc<Characteristics>` for `source` (1 atomic refcount bump, zero heap allocation for the characteristics) and record `(source, player, view)`. Evaluating `Condition::DealtCombatDamageBy { who, source: predicate }` checks recorded snapshots where `who.includes(controller, hit.recipient)` and `predicate.matches_characteristics(&hit.view, ...)`. This handles every edge case faithfully: a legendary creature that dies in combat, is bounced, or loses Legendary later in the turn still enables Blitzball (CR 608.2h); a nonlegendary creature that deals combat damage and later becomes legendary does not; noncombat damage (e.g., Vivi's trigger) and prevented combat damage do not.
- **As built (Slice 5):** the snapshot is an `ObjectLki` per distinct hit (one small allocation per unblocked attacker hit, not an `Arc` bump) and the observation is fact kind 23 on the damaged player, not relation kind 13; measure the hit cost in `card-perf` on stress shape 5.
- **Affected workload:** Combat damage application to players (1 `Arc::clone` per unblocked attacker hitting a player) and Blitzball activation legality check (linear over combat player hits this turn, typically 0–4). Linked stress shape: [`blitzball-legendary-combat-and-realm-reborn`](#stress-shapes).
- **Directed Rust test:** `fin::blitzball_activates_after_legendary_combat_damage_survives_death_and_rejects_noncombat` — Vivi Ornitier's noncombat 1-damage trigger does not unlock Blitzball; prevented combat damage does not unlock Blitzball; Freya Crescent (legendary creature) dealing combat damage unlocks Blitzball's `{T}, Sacrifice: Draw 2` even after Freya dies/is removed before activation; a nonlegendary creature dealing combat damage does not unlock Blitzball even if it later becomes legendary.

---

## Stress shapes

Boards to measure in `card-perf` via `bench_states` at sizes `4, 8, 16`:

1. **`vivi-high-power-payment`**: `Vivi Ornitier` pumped to power `N` (via `+1/+1` counters) + `N` untapped lands + mixed `{U}`/`{R}`/generic spells in hand; checkpoint at priority cast legality and `Decision::ManaCombination` offer filtering; grows Vivi's power `N` and available mana sources `N` (caches: `LayerBoard` power dependency and `PaymentModel` `ManaChoices::Combination`; action space width must remain `<= 2` and witness search must avoid O(N) split blowup).
2. **`yshtola-end-steps-and-genji-combats`**: `Y'shtola Rhul` + `Genji Glove` + `N` creatures with ETB / delayed end-step triggers; checkpoint at end-step trigger target choice and combat-1 attack declaration; grows `N` blink targets and `N` delayed end-step triggers across two end steps (caches: `TriggerIndex` for `StepStarted { step: End }`; step ordinal checks must remain O(1)).
3. **`balthier-fran-vehicles-and-crew`**: `Balthier and Fran` + `N` `Cargo Ship` Vehicles + `N` other creatures; checkpoint at crew payment selection and `DeclareAttackers` commit with `N` crewed Vehicles; grows `N` crew pairs in `TurnState.crewed_this_turn` and `N` attack triggers (caches: `LayerBoard` Vehicle static grants and `interchangeable.rs` crew folding; watch for quadratic crew-candidate or trigger-matching scans).
4. **`cargo-freya-restricted-mana-pricing`**: `Cargo Ship` + `Freya Crescent` + `N` Equipment (`Genji Glove`) + `N` non-Equipment artifacts (`Ring of the Lucii`, `Instant Ramen`) + `N` creatures; checkpoint at priority activation enumeration and payment for `Equip {3}` / artifact activations; grows `N` restricted mana sources × `N` spending contexts (caches: `LayerBoard` shared `Arc<SpendingObject>` and `PaymentModel` `PurposeMask` cache; watch for redundant `SpendingObject` allocations or payment-search expansion across restricted classes).
5. **`blitzball-legendary-combat-and-realm-reborn`**: `A Realm Reborn` + `Blitzball` + `N` legendary creatures and `N` noncreature permanents (Towns, `Instant Ramen`, `Ring of the Lucii`) after combat damage; checkpoint at postcombat priority activation & spell-payment enumeration; grows `N` granted any-color tap sources and `N` recorded combat-damage snapshots (caches: `LayerBoard` granted-ability evaluation and `PaymentModel` modal any-color sources; watch for payment-search slowdown when every permanent has a 5-color tap ability).

## Card-perf receipts (2026-12-05)

Host: M4 Max, macOS `/usr/bin/time -l` retired instructions. Release builds with
`cargo build --release --locked --manifest-path managym/Cargo.toml --example bench_steps --example bench_search`
(workspace defaults, no `benchmark` feature): base `5feea24c69` (merge-base with
`main`) from a `git archive` copy, candidate `4b5b28b972`. Two runs per side, in
opposite order.

| Benchmark | Base instructions | Candidate instructions | Change | Digest (both sides) |
|---|---|---|---|---|
| `bench_steps` | 35.63e9 / 35.64e9 | 38.60e9 / 38.49e9 | **+8.2%** | `3012881727928954212` (512 games, 115,897 steps) |
| `bench_search` | 661.6e9 / 662.3e9 | 750.4e9 / 750.5e9 | **+13.4%** | `5016026495055840944` (seed 0) |

Behavior is identical and the cost is not. Neither curated deck holds a FIN card,
so the cost comes from shared paths the slices added to every game.

**New-card stress states.** `bench_states` had no FIN boards. The new
`managym/examples/bench_states/fin.rs` adds all five plan shapes. It
reports `calls` / `states` / `triggers_found` per checkpoint at sizes 4, 8, 16:

- `vivi-high-power-payment`: actions are flat (7/0/0 calls). The combination
  offers are N + 1, and search simulations grow 20/36/68 with the offers.
  Linear.
- `yshtola-end-steps-and-genji-combats`: priority and attack search
  trigger-source scans grow 73/101/157 (linear). The blink-target search reaches
  1224/3528/11608 trigger sources: simulations grow with the N + 2 offers
  (24/40/72), and each rollout's work is linear (51/88/161). That makes the whole
  search quadratic, as with other target-choice rollouts.
- `balthier-fran-vehicles-and-crew`: actions 6/10/18. Crew-choice search is
  flat. Attack search boards grow 56/88/152 (linear).
- `cargo-freya-restricted-mana-pricing`: the board is N Gloves, N/2 other
  artifacts and two Ogres, which fits the vector layer's 40 permanents. Actions
  are 8/13/23. Priority search makes 142/432/1375 payment calls over
  32/48/80 simulations, so each rollout's work is linear (4.4/9.0/17.2); the
  search adds one rollout per equip offer. Equip search is flat.
- `blitzball-legendary-combat-and-realm-reborn`: the actions layer makes
  73/109/168 payment calls (sublinear). Postcombat search makes
  9174/15589/24126/36631 calls at 4/8/12/16 with a fixed 28 simulations. This is
  mildly superlinear (×1.7, then ×2.35 from 8 to 16). The post-Slice 10
  trace below isolates the cost of paying for the same spell on these boards.

Blitzball's postcombat payment work grows faster than board size from 8 to
16 even at a fixed rollout count. The pass 2 review below measures what
remains after the free-tap change.

### After Slice 10 — `optimize` for FIN search replies

Candidate `cf865c2872` and its merge base with `origin/main`, `4668922a96`,
ran on the same M4 Max with rustc 1.98.1. Both used workspace-default
`cargo build --release --locked --manifest-path managym/Cargo.toml --example bench_steps --example bench_search`.
Each executable ran once with its default inputs under `/usr/bin/time -l`.
Prior runs placed expected peak RSS below 64 MiB per executable. This run
peaked at 37 MiB, rounded up.

| Benchmark | Base instructions | Candidate instructions | Change | Matching behavior |
|---|---:|---:|---:|---|
| `bench_steps` | 35,687,090,109 | 35,871,529,293 | +0.52% | 512 games, 115,897 steps, zero capped, digest `3012881727928954212` |
| `bench_search` | 665,807,527,833 | 666,972,429,681 | +0.17% | 40 decisions per seed, zero cap hits. Digests in seed order 1–3 are `16887867001761502607`, `4762082723140902459`, `5016026495055840944` |

All three full BLAKE3 score digests, action-count sequences and simulation
counts matched across builds. Both instruction deltas are below the 2% gate.

The candidate's benchmark-feature `bench_states` ran all five recipes above
with all default layers and `--sizes 4,8,16`. Its 279 rows yielded digest
`1b2ad021f4bd806f68622faee01b3f5772ca707bac70878c128fd8fa00c6ef69`.
Each triple below follows that size order.

| FIN board and checkpoint | Work per decision or search reply | Effect of doubling the size |
|---|---|---|
| Vivi, priority and mana combination | Priority payment calls 7 / 0 / 0. Combination search simulations 20 / 36 / 68. | Each point of power adds one two-color split. |
| Y'shtola and Genji, blink target | Search examined 1,224 / 3,528 / 11,608 trigger sources across 24 / 40 / 72 simulations. | Whole-reply work grew 2.88× then 3.29×. Sources per simulation were 51 / 88 / 161. |
| Balthier and Fran, crew and attack | Crew search built 19 / 17 / 17 boards. Attack search built 56 / 88 / 152 boards at eight simulations each. | Attack board builds grew by eight per added Vehicle. The recipe crews one Vehicle while the pool of eligible Vehicles and creatures grows. |
| Cargo Ship and Freya, priority | Search made 142 / 432 / 1,375 payment calls across 32 / 48 / 80 simulations. Maximum calls per payment plan stayed at 10. | Whole-reply calls grew 3.04× then 3.18×. Calls per simulation were 4.4 / 9.0 / 17.2. The equip checkpoint took 60 / 99 / 58 calls. |
| Blitzball and A Realm Reborn, postcombat | Action enumeration took 76 / 112 / 168 payment calls. Search took 9,174 / 15,589 / 36,631 calls at 28 simulations each. | Search grew 1.70× then 2.35×. Size 4 to 16 was 3.99× overall. Extra search-only measurements at 6 and 12 gave 13,810 and 24,126 calls. |

**Scope for `engine-measure`.** Measure Y'shtola's blink-target trigger scans
and Cargo Ship/Freya's priority payment calls. Both complete replies grew
over ninefold for a fourfold increase in size. For Blitzball, isolate the
8-to-16 postcombat payment-call growth with its fixed simulation count.
The checkpoint profiles and the resulting slice follow below.

### After Slice 10 — profile of the three FIN search checkpoints

**One new slice.** A Realm Reborn grants enough free five-color taps to
pay ordinary spells outright. The payment solver still constructs ordered
witnesses for yes/no questions about those spells. Slice 11 below targets
that work.

The engine and semantic content at `7e9fbb8938` match the measured
`cf865c2872` trees. In the uninstrumented release comparison above, elapsed
time was 2.77 s base / 2.79 s candidate for steps and 49.24 s / 41.19 s for
search. The candidate retired 0.52% and 0.17% more instructions respectively.
The wall times are single observations on a shared host. The candidate's
1 ms CPU samples put 84 steps samples in `Observation::populate_permanents`
and 217 search samples in `priority_action_space` at the top of the stack.
Those engine-wide costs belong with `engine-performance`.

Rerunning the five FIN recipes reproduced all 279 work rows and their digest.
For attribution, a diagnostic selected one checkpoint at a time, sampled the
standard three search timings, then traced each root action and four native
rollout steps with the harness's four worlds and stream seeds. The nine traced
replies reproduced the harness's payment and trigger counters and witness
digests. CPU sample counts below include descendants once per sample and
exclude fixture setup. The two short profiles support only coarse attribution.

| Checkpoint | Attribution at sizes 4 / 8 / 16 | Decision |
|---|---|---|
| Y'shtola, blink target | Committing all root choices examined 280 / 936 / 3,400 trigger sources. Subsequent steps examined 944 / 2,592 / 8,208. Four worlds score each of 6 / 10 / 18 legal targets. At size 16, 2 of 19 search samples included `check_triggers_for_event`. | Wider target choice and more trigger sources both contribute. The profile gives no target in first-end-step bookkeeping. Keep every blink choice. |
| Cargo Ship and Freya, priority | The root actions took zero witness calls at all sizes. Rollouts starting with equip accounted for 118 / 374 / 1,150 of the 142 / 432 / 1,375 calls. Each plan stayed within 10 calls. At size 16, 4 of 15 search samples included `activation_payable`. | More Gloves lead to more equip rollouts and payment requests. No restricted-mana slice. |
| Blitzball and A Realm Reborn, postcombat | At sizes 8 and 16 the same seven actions produced 28 simulations and 606 / 622 plans. Calls per plan rose from 25.7 to 58.9. Casting Gray Ogre as the first action in each world alone took 2,564 / 6,848 calls. Recursive `PaymentModel::witness` appeared in 11 of 26 / 52 of 76 search samples, reached through tap offers, mana-mode checks and spell pricing. | The trace counted 21 / 24 cast actions. Most of the growth comes from the cost of answering payment questions. Replacing Capital City with Rumble Arena, which has the same battlefield mana outputs, reproduced both whole-reply call counts exactly. |

A control cast Gray Ogre with N Bender's Waterskins and N/3 Rumble Arenas
(rounded down). It took 69 / 128 / 170 witness calls on both the base and
candidate, with byte-identical ordered offers and witness digests. The
expensive mixed board with the global mana grant is the target for Slice 11.

A positive-only affordability probe ran in a source archive. For one ordinary
mana obligation it counted distinct untapped sources that could each tap for
any of the five unrestricted colors at no other cost. When those sources
alone could cover the entire cost, it answered yes. One pass checked every
such answer against the original solver and reproduced the search digest.

| Postcombat search | Size 4 | Size 8 | Size 16 |
|---|---:|---:|---:|
| Witness calls, candidate → probe | 9,174 → 1,563 | 15,589 → 2,069 | 36,631 → 10,150 |
| Four Gray Ogre root casts, candidate → probe | 1,264 → 232 | 2,564 → 180 | 6,848 → 336 |

For `blitzball-legendary-combat-and-realm-reborn --sizes 4,8,16 --layers search`,
including priority, postcombat and setup, the benchmark-feature process went
from 4,367,047,498 to 1,949,727,260 retired instructions (−55.4%).
Peak RSS was 47 MiB or less. All 420 postcombat transitions matched on chosen
action, ordered action space, pending choice, skip count and match-state hash.
Bypassing requests also changes the benchmark's digest over *requested*
witnesses. The checked pass retains those requests. The local profiles,
per-action traces and `rainbow-probe.patch` are in
`.cache/mtg711-perf/slice10/engine-measure/`.

## Engine measure (2026-12-05, before Slice 9)

Same host, method and base as card-perf. Each first-parent commit was built from
a `git archive` copy (`tar -m`, so a shared target dir rebuilds) and run once on
`bench_steps`. Every digest matches `3012881727928954212`.

| Point | `bench_steps` instructions | Step |
|---|---|---|
| base `5feea24c69` | 35.72e9 / 35.74e9 | — |
| branch start `1f2d8ce264` | 35.63e9 | ≈ base |
| Slice 1 `0828316e72` | 35.55e9 | −0.2% |
| **Slice 2 `1fb83b2f6d`** | **37.78e9 / 37.90e9** | **+6.3%** |
| Slice 3 `5b56f017f5` | 37.86e9 | ≈0 |
| Slice 4 `67aeef4c24` | 37.99e9 | +0.3% |
| merge `2be4687938` | 37.91e9 | ≈0 |
| Slice 5 `d88bbc0c3b` | 38.00e9 | +0.2% |
| merge `71e71af6e5` | 38.12e9 | +0.3% |
| Slice 6 `bf7de09710` (catalog only) | 38.53e9 | +1.1% |
| HEAD `4b5b28b972` | 38.49e9 / 38.60e9 | — |

**Cause of the regression.** `Game::on_step_start` (`tick.rs:347`) calls
`self.state.turn.record_occurrence(step)` at **every** step start. `self.state`
is `TrackedState`, and its `DerefMut` bumps every cache revision. That drops
the layer board, trigger index and characteristics cache at every step for
every game, FIN card or not. The profile shows it as more `evaluate_board`,
`CharacteristicView::matches`, `DerivedCache::invalidate` and
`build_trigger_index`. Two checks confirm it, both with digests unchanged:
- Slice 2 with only that call deleted: 35.49e9.
- HEAD with the write routed through `TrackedState::turn_history_mut` (bumps only
  `history`, and only at `BeginningOfCombat`/`End`): `bench_steps` 36.30e9 /
  36.18e9 (+1.3–1.6% vs base, was +7.7%) and `bench_search` 665.9e9 (+0.6%,
  was +13.4%).

**Residual (~1.5% `bench_steps`) after the fix.** Slices 3–5 add ≈0.2–0.3% each,
in the run-to-run noise. Slice 6 changes only the catalog and adds 1.1%. Three
sampled runs per side show no function that scans the catalog. They show
inlining changes (`Game::characteristics` and `object_pt` now appear as
symbols) and more allocator `madvise`. That is codegen and layout drift, with
no target to plan against. Follow-up for `engine-performance`, not this Task:
catalog growth costs ~1% per ~20 cards in games that never see those cards.

Prototype builds, profiles and binaries are in `.cache/mtg711-measure/`
(`slice9-prototype.patch` is the measured HEAD fix; `bin/varB` its binaries).

---

## Slices (in build order, riskiest primitive first)

### Slice 1 — done in `0828316e72` (Vivi Ornitier, `Effect::AddManaCombination`). Built as a finalized output: `materialize_mana_combination` turns X into one `Decision::ManaChoice` mode per non-decreasing color multiset, reusing `PaymentModel`, feasibility filtering, labels and replay unchanged. Width is X+1 for two colors (17 at power 16; payment offers only feasible splits, e.g. `{U}{R}`/`{R}{R}` for `{1}{R}`). The bounded sequential `Decision::ManaCombination` was not built; revisit in `card-perf` only if `vivi-high-power-payment` shows cost or a five-color combination card arrives. Tests: `fin::vivi_ornitier_*` (3), observability witness.

### Slice 2 — done in `1fb83b2f6d` (Y'shtola Rhul, Genji Glove). Counts live once, on the active player's `PlayerTurnHistory.{combat_phases, end_steps}` (incremented in `on_step_start` via `TurnState::record_occurrence`), not duplicated on `TurnState`; `TurnState::first_of_turn` backs `Condition::FirstOfTurn`. `TurnState.additional_end_steps: u32` repeats `(Ending, 0)` from `next_step_position` like an additional combat and is cleared by `start_cleanup` (CR 725.1d). v11 append-only: `player::ADDITIONAL_END_STEPS` (79), `turn_state::{COMBAT_PHASES, END_STEPS}` (31, 32); `earlier_archive_layout` strips them for HOB-3 writers (schema `881f44c6…`). Six protocol schemas, pyi, experience models, Academy types and text updated. Tests: `fin::{yshtola_rhul_*(2), genji_glove_*}`, `turn::additional_end_steps_*`, observability (107 effect variants). Not built: the delayed-trigger-in-extra-end-step and unequip-in-response directed cases; fold them into Slice 7's synergy checks (Fire Crystal shell). Ultima's `EndTheTurn` clearing is covered by the `turn.rs` unit test; Slice 6 adds the card-level check. Python checks after the extension rebuild: archive, text observation, input scales (widths 105/41), pinned pilot, public API, named layout — 192 passed. State hashes move on every turn (non-zero `combat_phases`/`end_steps`): refresh fixtures at the final handoff.

### Slice 3 — done in `5b56f017f5` (Balthier and Fran). `TurnState.crewed_this_turn` (sorted exact `(crewer, vehicle)` pairs, recorded at crew activation commit, cleared each turn; hashed, folded in `interchangeable.rs`). Read through `TriggerSubject::CrewedByThis { predicate }` beside `CreatureDamagedByThis`, not the planned `SourceRelation` (it never sees the candidate's identity; see `scratch/questions.md`). Observed as `PermanentData.crewed_vehicles` (mirrors `damaged_permanents`) and v11 relation kind 12 (KIND category 11→12; old checkpoints read kind 12 in their overflow slot); `earlier_archive_layout` strips kind 12 with the Slice 2 columns. Six protocol schemas, pyi, experience models, Academy types, text and public API updated. Tests: `fin::balthier_and_fran_*` (3: anthem/vigilance/reach, two paid triggers for two Balthier-crewed Vehicles and none for an Ogre-crewed one, no trigger in combat 2, CR 400.7 after Balthier blinks, decline adds no combat, opponent sees 3 kind-12 rows); fin 29, observability 102, catalog 23, protocol schema 21, engine turn 8; Python after extension rebuild: archive, text, pinned pilot, public API, input scales, named layout — 178 passed. Not built: countered-crew (CR 702.122d) and Vehicle-blink directed cases → Slice 7 cross-card checks (with Cargo Ship/Magic Damper per synergy 2).

### Slice 4 — done in `67aeef4c24` (Cargo Ship, Freya Crescent). `SpendingObject.types: CardTypes` replaces `creature: bool` (`ActivateCreatureSubtype` reads `types.is_creature()`); `SpendingContext::Activate.equip` from `ActivatedAbilityDefinition.equip`; `SpendPredicate::{ActivateCardType(CardType), ActivateEquip}` with `describe()` text ("abilities of artifact sources", "equip abilities"). `finish_object` still shares one `Arc<SpendingObject>` per permanent and varies only `equip` per ability; `assert_finished` checks the shared source and each ability's flag. Off-battlefield pricing (`card_activation_cost`) passes types and equip. `CardTypes` is a `BTreeSet`, not a bitset: a new snapshot clones it only when the source's types or subtypes change. Tests: `fin::cargo_ship_*` (equip paid by Ship alone, Sol Ring castable, Divination and the Ogre's granted Boomerang ability refused, ward-style resolving refused, Crew 1 with two creatures) and `fin::freya_crescent_*` (own-turn flying only, Colossus Hammer castable, Sol Ring and the granted non-equip ability refused, re-equip offered). fin 31, n_r 132, observability 102, catalog 23, state `mana::` 15, engine `mana::`/`layers::`/vocabulary 139. Fixed two earlier-slice escapes the diff verifier caught: `registered_mana_activations_consume_finite_payment_resources` now knows `AddManaCombination` (Slice 1), and `named_layout_matches_every_encoder_width` pins player 80 / turn state 33 (Slice 2). Scryfall fixture entries added by hand for Balthier and Fran, Cargo Ship and Freya Crescent (`scripts/refresh_card_fixture.py` embeds a personal contact and is blocked here; see `scratch/questions.md`). Not built: an off-battlefield artifact activation (cycling an artifact card) directed case — no catalog artifact cycles yet; covered when Capital City-style hand activations meet an artifact in Slice 7. Diff verifier from `f6fb5161b9` on `cac049b8bb` passed in 21m44s on a shared host: conformance 3, rules 351 (2 skipped), card roots 2,423, engine lib 61 + 40. Python checks (pinned pilot, public API) deferred to the final handoff with the extension rebuild.

### Slice 5 — done in `d88bbc0c3b` (Blitzball). Combat hits on players snapshot their source as an `ObjectLki` (`snapshot_current_permanent`) in `TurnState.combat_hit_sources` (distinct (player, appearance-as-it-was) entries, cleared each turn, hashed in `CanonicalTurn`, pinned in `interchangeable.rs`, `revisions.history` bumped); `Condition::DealtCombatDamageBy { who, source }` matches them through `lki_matches_predicate`, so no new matcher. Observed as `PlayerData.combat_damage_sources: Vec<(Option<i32>, bool)>` on the damaged player (registry key, none face down; legendary then) and v11 fact kind 23 `combat_damage_source` (`source_definition`, `value`) instead of the planned relation kind 13 (relations have no legendary column); `earlier_archive_layout` strips kind 23 with the other FIN additions. Experience schema, pyi, experience models/projection, Academy types, text and the text-field map updated. Tests: `fin::blitzball_*` (2: any-color mana; no draw before combat; Freya's hit unlocks it and still counts after she leaves; the fact row in v11; Vivi's noncombat ping, a nonlegendary Ogre hit and a legendary hit on Blitzball's controller do not, with the opponent's Blitzball unlocked in the same position). fin 33, observability 102, catalog 23, engine layout/encoder/vocabulary/damage/turn 36, experience protocol 7, `cargo check --features python`. Not built: prevented-damage and later-becomes-legendary directed cases (by construction; no FIN-cohort enabler) → Slice 7 if a card allows. Python checks (archive, text, public API record for the new `Player.combat_damage_sources`) deferred to the final handoff with the extension rebuild.

### Slice 6 — done in `bf7de09710` (19 colored cards + `token.hero`, `token.moogle`). Pure catalog composition, no engine change; local `creature_card`/`spell_card`/`dies_trigger`/`each_opponent` helpers in `fin.rs`. Ultima's dies triggers from its own resolution are discarded with the stack (the engine's `EndTheTurn` collects then clears pending triggers, CR 725.1a), so Guard/Rat leave no tokens under Ultima — the plan's expectation, tested. Coeurl's nonenchantment check is tested on a Hill Giant given Enchantment by a layer-4 effect (Esper Maduin is only a back face). Overkill's `-9999` is observed on a creature pre-boosted by +0/+10000 (shared effect `ModifyPt` toughness −9999, v11 rows encode); CR 704.5f kill through indestructible tested. Tests: `fin::core_and_mana::*` (17); fin 50, catalog 23 (incl. scryfall), observability 102. Scryfall fixture rows for the 19 appended in sorted position (text insert, not re-dump); their 19 `review.jsonl` rows removed. Not built: v11 tensor check of the signed value beyond `InputRows::read` succeeding; the cross-card synergy shells (Ultima + Y'shtola's real extra end step via the card, Fire Crystal) → Slice 7.

### Slice 7a — done in `da1c66c218` (17 FIN artifacts/Towns, `ogw.wastes`, `ActivatedAbilityDefinition::cycling`); its tests were fixed in `2045f7f3fe` (Capital City's filter and Ring of the Lucii's tap ability are activated ability 0, PuPu UFO's deck lists the Towns it places, the Wastes test refreshes priority and reads `basic` from the object).

### Slice 7b — done (`28925fa2f0`, `8d5cbbddcf`, `49e1984bb9`, `e04d190a5a`). Synergies `fin::synergies::*` (2): The Fire Crystal's copy made in Y'shtola's first end step is sacrificed when the additional end step begins (also its first behavior test: haste grant, copy ability); Ultima cast at flash speed (Whirlwing Stormbrood) in that first end step destroys Y'shtola, clears the scheduled step and passes the turn. Printings: `refresh_printings.py` on Scryfall Default Cards 2026-12-05, kept to `fin.*`/`ogw.*` (44 booster, 7 reprint rows; unrelated drift in `scratch/questions.md`). Academy fixtures refreshed. Handoff found a Slice 5 escape: fact kind 23 writes id 0 but was not an ordinal-id kind, so v11 preparation failed on any game with combat damage (`test_input_scales`); fixed in `manabot/policy/prepare.py`, named layout pins kind 23, public API records `Player.combat_damage_sources`. fin 61, n_r 133, catalog 23, observability pass. Diff verifier from `71e71af6e5` on `a79efc1f92` passed in 235s (first full run 903s; card roots 2,454, rules 336 (2 skipped), engine lib 62 + 40, Python 316).

- **Final [handoff checks](docs/development.md#card-batch-handoff-checks) — all passed on `e04d190a5a` (extension rebuilt from that source):** conformance 3, catalog scryfall 12, state_edit 23, nextest vocabulary/effect 23; Python text 14, input scales 14, vocabulary/admission/pinned pilot/record coverage 46, env layout/edits/archive 67, public API check + contract 16. Commands:
  1. `(cd managym && cargo test --test conformance_tests)`
  2. `(cd managym && cargo test -p managym-cards --test catalog scryfall::)`
  3. `(cd managym && cargo test -p managym-engine --lib state_edit)`
  4. `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)')`
  5. Rebuild and atomically install the CPython 3.13 native extension (`maturin build --release`), then from repository root:
     - `uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q`
     - `uv run --extra dev pytest tests/model/test_input_scales.py -q`
     - `uv run --extra dev pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py tests/model/test_record_coverage.py -q`
     - `uv run --extra dev pytest tests/env/test_named_observation_layout.py tests/env/test_game_state_edits.py tests/env/test_observation_batch_archive.py -q`
     - `uv run python scripts/public_api.py check && uv run --extra dev pytest tests/test_public_api_contract.py -q`


### Slice 8 — done in `299776394d` (concept review 1, f1). `DamageRecipient` and `record_combat_player` are gone; `DamageHistory` holds permanent-to-permanent `DamagePair(ObjectId, ObjectId)` rows (same serialized shape for those rows). `TurnState::combat_players(source)` reads `combat_hit_sources` by the snapshot's exact `ObjectLki.object`, sorted and deduped (a double-striker can leave two snapshots for one player if its characteristics change between steps); it backs both `combat_damage_to_players` observations and `Scope::DamagedBySourceInCombat`. `snapshot_current_permanent` cannot be `None` for a combat source (CR 510.1: only battlefield creatures deal combat damage); a `debug_assert!` holds that, and 32 combat-damage card tests plus the full card roots ran in debug without tripping it. `hash.rs` and `interchangeable.rs` needed no edit: each keeps one combat-hit field. CR 400.7 is checked in `fin::blitzball_taps_for_any_color_*`: Freya's row shows `[1]`, her return from the graveyard is a new permanent with none, and Blitzball still unlocks. Diff verifier from `34963e73a5` on `299776394d` passed in 383s (conformance 3, rules 344 (2 skipped), card roots 2,577 (5 skipped), engine lib 62 + 40, Python 276).

- **Handoff on `2656228332` (release extension rebuilt from `299776394d`):** handoff checks 1–5 all passed (conformance 3, scryfall 12, state_edit 23, vocabulary/effect 23; Python text 14, input scales 14, vocabulary/admission/pinned pilot/coverage 46, layout/edits/archive 67, public API check + contract 16). Two Academy opening fixtures refreshed (digests only). A wider `tests/academy -k academy` run (549 passed) found the authored-match receipts stale since Slice 6 (definition ids shift with the catalog; Slice 2 counts move every hash) and `semantic_conformance_tests` failing on every frozen case; neither binary is in the diff verifier's selection. Recorded a `fin-1-core` set: semantic evidence keeps 14 cases / 2,810 commands and outcomes, authored match keeps its summary, 174 Commands and winner, parity 1,050 viewer comparisons with no divergence; `semantic_conformance_tests` 20 passed, authored-match/learn evidence 15 passed.

### Slice 9 — done in `6940d37a53` (engine-measure). `on_step_start` writes `combat_phases`/`end_steps` through `turn_history_mut` only at `BeginningOfCombat`/`End`; `TurnState::record_occurrence` deleted; `ReadSet::condition` declares `history` for `FirstOfTurn`. Release on the same host vs base `5feea24c69`: `bench_steps` 35.87e9 vs 35.68e9 (+0.5%, was +7.7%), digest `3012881727928954212`; `bench_search` 667.5e9 vs 661.6–662.3e9 (+0.8%, was +13.4%), digest `5016026495055840944`. `bench_states yshtola-end-steps-and-genji-combats --sizes 4,8,16`: search boards fall at every checkpoint (blink-target 897/1516/2722 → 585/996/1786; attack and priority −29 to −31), no counter rises, per-row outputs and witness digests identical (the aggregate digest moved with the synced engine's match-state hash). Tests: `fin` 61, `turn::additional_end_steps_*`. Diff verifier from `f46f89fa7d` on `6940d37a53` passed in 304s. Engine-performance review re-ran `bench_steps` on the same binaries, alternating order: base 35.65e9 / 35.59e9, `6940d37a53` 35.90e9 / 35.83e9 (+0.6%), digest `3012881727928954212` on all four. No branch regression remains to chase; the open follow-ups are the catalog-growth cost (~1% per ~20 cards, `engine-performance`) and measuring `blitzball` postcombat search growth (×2.35 from 8 to 16, attributed in the post-Slice 10 profile above).

### Slice 10 — Ship-review 1 CI repair — built `4f39a9b073`

Wastes off `format::basics()` (non-snow basics with a basic land type, MTR 7.3; still in `unlimited` for Constructed, CR 100.2a; `subtype::BASIC_LAND_TYPES` shared with `PropertyValue::basic_land_types`), `public_facts::same_player` folds `turn_history.{combat_phases, end_steps}` while `additional_end_steps` still cuts (new `public_facts_step_counters_fold_passes_but_scheduled_end_steps_cut` fails on the old comparison), Scene multiplicity gradient check in float64. Checks on `4f39a9b073` (2026-12-05): public_facts 31/31, format 8/8, ogw 7/7, fin 62/62, catalog 27/27, conformance 3/3, state_edit 24/24, nextest observability filter 23/23, pytest format/scene/observation-contract 77/77, text_observation 14/14, input_scales 14/14; `verify_plan.py run --base e19f2d197d` passed in 219 s (288 pytest). CI rerun on PR #787 is the remaining confirmation.

### Slice 11 — free five-color tap shortcut rejected

The proposed shortcut counted distinct untapped five-color sources to answer
affordability without constructing an ordered payment witness. At pass start
`db10193ce6`, the release `bench_states` search for
`blitzball-legendary-combat-and-realm-reborn --sizes 4,8,16 --layers search`
reproduced the probe's postcombat witness calls (9,174 → 1,563, 15,589 → 2,069
and 36,631 → 10,150). The full recipe retired 4,424,929,147 instructions before
the shortcut and 1,991,711,077 with it (0.84 s and 0.62 s on the shared host).
All 420 earlier trace rows agree on ordered offers, pending choice, skip count,
action label and resulting state hash.

The size-4 postcombat reply exposes the conflict. Bypassing 510 of 613 plans
changes its witness digest from `11047999505237750415` to
`1109615327182840072`. All six checkpoint digests changed.
`benchmark_payments::end_plan` hashes each requested first witness, including
those built only to answer yes or no. Running the solver beside every shortcut
success restored every work counter and digest, including the original 9,174
calls. The deletion therefore fails the exact-digest gate. The probe was
reverted. A revised slice would need to reduce the cost of constructing the
same ordered witnesses. No such implementation was measured in this pass.

### Performance review after the Slice 11 revert

The retained candidate `b852774525` and pass start `db10193ce6` have the same
engine and semantic trees. Rebuilding the two default release executables
reproduced the pass-start binaries byte for byte. The earlier curated
comparison preceded the sync, so this review rebuilt the candidate and its
merge base `89052b7c38` with rustc 1.98.1 and `cargo build --release --locked`.
Both ran on the same M4 Max under `/usr/bin/time -l`, with default inputs.

| Workload | Base instructions | Retained instructions | Change | Behavior |
|---|---:|---:|---:|---|
| `bench_steps` | 35,393,573,563 | 35,604,652,464 | +0.60% | 115,897 steps in 512 games, zero capped, digest `3012881727928954212` |
| `bench_search` | 656,653,990,584 | 657,567,970,355 | +0.14% | All 120 replies matched on action counts. Full score digests and simulation totals matched for each seed (8,448 / 7,168 / 6,656 simulations), zero cap hits. |

Separate one-second CPU samples at 1 ms put `Observation::populate_permanents`
at the top of the stack 42 times for steps and `priority_action_space` 45 times
for search. The earlier profiles identified the same hotspots. Those remain
engine-performance follow-ups. The rejected tap shortcut contributes no
speedup to the retained branch.

All five FIN recipes at sizes 4, 8 and 16 reproduced the earlier 279 outputs,
payment-witness digests and aggregate digest. Across the sync, 21 search
rows built fewer boards (1–158 fewer). All other work counters matched.
Within Slice 11, all six retained Blitzball search rows matched the pass-start
work counters exactly. Comparing the saved probe against those rows confirmed
six changed witness digests even though all 420 traced transitions matched.
On the retained engine, Balthier's attack search now builds 29 boards at
each size. Y'shtola's blink search still examines 1,224 / 3,528 / 11,608
trigger sources, and Cargo Ship/Freya still uses 142 / 432 / 1,375 payment
calls as their choices widen.

All 62 FIN card tests, 93 mana tests and the FIN fixture test covering every
size passed in debug on the retained tree. The curated runs peaked below
37 MiB RSS (64 MiB expected). The raw comparisons, CPU samples and debug
logs are in `.cache/mtg711-perf/review-b852774525/`.

### Slice 12 — combine the free tap's fee and output transitions

Slice commit `ac7d593615`, pass start `35ad17d1b7`. In the preceding profile,
52 of 76 size-16 postcombat search samples
were inside `PaymentModel::witness`. The pure solver now reserves a free
tap and tries its output modes in order against the caller's obligations.
It records the activation, zero-fee Spend and selected mode in the first
successful witness. Activations with fees, chosen objects, life changes,
sacrifices or limited uses follow the ordinary search.

Each row measures one complete release `bench_states` invocation for
`blitzball-legendary-combat-and-realm-reborn --sizes N` on the M4 Max.
Both builds used `--locked --features benchmark`. The measured processes
peaked below 48 MiB RSS (64 MiB expected).

| Size | Base instructions | Candidate instructions | Change | Postcombat witness calls | Postcombat plans |
|---:|---:|---:|---:|---:|---:|
| 4 | 654,422,548 | 510,148,493 | −22.0% | 9,174 → 4,474 | 613 |
| 8 | 1,108,329,039 | 948,280,858 | −14.4% | 15,589 → 7,021 | 606 |
| 16 | 3,080,368,998 | 2,469,586,879 | −19.8% | 36,631 → 16,557 | 622 |

The 613-plan digest was `11047999505237750415` on both builds. All 54
recipe rows matched on output, plan count and witness digest, including all
six search rows. Each size reproduced its full recipe digest. All 420
postcombat trace rows matched on ordered offers, pending choice, skipped
decisions, chosen action label and resulting state hash. The size-16
postcombat reply still used seven offers and 28 simulations. Doubling the
size from 8 to 16 still more than doubles the calls.

Default uninstrumented release `bench_steps` reproduced 115,897 steps and
digest `3012881727928954212` over 512 uncapped games. Compared with the
previous review's retained engine, instructions went from 35,604,652,464
to 35,689,204,385 (+0.24%). `bench_search` reproduced all 120 action
counts, three score digests, simulation totals and zero cap hits, with
657,567,970,355 → 657,903,757,070 instructions (+0.05%). Raw results are
under `.cache/mtg711-perf/slice12/`.

All 94 debug mana tests, the layer binding check and the FIN fixture at
every size passed. On `2e54f40023`, `uv run --no-sync python
scripts/verify_plan.py run --base 35ad17d1b7` passed in 230.281 seconds
(3 conformance, 354 rules, 2,596 card, 40 vector and 235 Python tests).

### Performance review, pass 2 — keep Slice 12 and iterate on the source scan

Slice 11 saved work by omitting requested witnesses and had to be reverted.
Slice 12 achieved its target against `35ad17d1b7`. Constructing the same
first witnesses took 22.0%, 14.4% and 19.8% fewer instructions for the full
Blitzball recipe at sizes 4, 8 and 16. All six search witness digests and
all 420 postcombat transitions matched, including ordered choices and state
hashes. Those savings apply to the benchmark-feature recipe.

Rerunning all five FIN recipes reproduced all 279 rows' outputs, plan counts
and witness digests from before Slice 12, along with the aggregate digest.
All 62 FIN card tests and 94 mana tests passed again with debug assertions.

The review head `46cf5dde77` has the same engine tree as `ac7d593615`.
The same M4 Max ran the archived merge-base binaries (`89052b7c38`) and the
candidate with rustc 1.98.1, locked release defaults and trivial skipping.
Separate CPU samples kept the following retired-instruction runs uninstrumented.

| Default workload | Merge base | Candidate | Change | Behavior on both |
|---|---:|---:|---:|---|
| `bench_steps` | 35,356,010,975 | 35,682,422,844 | +0.92% | 115,897 steps, 512 games, zero capped, digest `3012881727928954212` |
| `bench_search` | 656,613,087,213 | 657,725,335,092 | +0.17% | All 120 action counts, three full score digests and 8,448 / 7,168 / 6,656 simulations matched, zero cap hits |

The curated runs showed no speedup. One-second profiles again found
`populate_permanents` (38 leaf samples in steps) and `evaluate_board` and
`priority_action_space` (45 and 31 in search). These remain global
`engine-performance` follow-ups.

The FIN-specific cost is still visible at fixed width. With seven root
offers and 28 simulations, size 8 → 16 increased plans from 606 to 622
and witness calls from 7,021 to 16,557 (2.36×). Across the four worlds,
committing the Gray Ogre root cast alone went from 1,204 to 3,112 calls.
In a fresh size-16 checkpoint profile, 32 of 54 search samples were in
`PaymentModel::witness` or its callees. Nine were in `cost_coverable`,
which scans every remaining source to compute an optimistic supply bound.

**Slice 13 target.** In `managym/src/flow/mana.rs`, probe ending
`PaymentModel::cost_coverable` as soon as the accumulated usable total and
color upper bounds cover the current cost. Additional sources can only
increase those bounds. The ordinary search must still construct the first
witness. Compare against `ac7d593615` on the full recipe at 4 / 8 / 16,
including retired instructions and time spent in the scan. Calls can stay
unchanged for this probe. Keep it only if the measured cost falls with the
same outputs, all six witness digests and ordered transitions. Check the
curated pair for the cost of checking the bound earlier on smaller boards.
Raw review outputs and CPU samples are in
`.cache/mtg711-perf/review-46cf5dde77/`.

### Slice 13 — stop the per-cost source scan once both bounds cover the cost

Slice commit `5f2e7f6d0d`. Pass start `d8cd13abf2` has the engine sources
of `ac7d593615`. A prefix
of the sources can already supply enough usable units and cover the current
pips in the optimistic pool. Later sources can only increase those bounds.
The witness search still has every source and mode in its original order.

On the M4 Max, each full release `bench_states` process ran the Blitzball
recipe at one size with `--locked --features benchmark` and default workspace
members. The scan measurements come from a separate postcombat trace of
seven root offers in four worlds. That driver counted each source slot
visited and timed the bound calls. The release timings used no scan clocks.

| Size | Full recipe instructions, base → candidate | Change | Postcombat bound calls | Source slots, base → candidate | Time in bound, base → candidate |
|---:|---:|---:|---:|---:|---:|
| 4 | 587,721,633 → 584,941,657 | −0.47% | 3,877 | 38,759 → 27,790 | 0.354 → 0.272 ms |
| 8 | 949,950,895 → 913,226,256 | −3.87% | 6,411 | 115,610 → 68,817 | 0.979 → 0.589 ms |
| 16 | 2,471,811,660 → 2,286,372,042 | −7.50% | 15,507 | 527,764 → 303,255 | 3.992 → 2.280 ms |

The table uses the second pair, run candidate first at each size. The first
pair gave −1.31%, −3.84% and −7.41%. The size-4 process totals varied more
between pairs than the saving within either pair. Both versions matched
slice 12 on all 54 rows, including work counters, all six search witness
digests and the three full recipe digests. All 420 traced transitions matched
byte for byte. The scan costs less per call. Postcombat witness calls still
grow from 7,021 to 16,557 between sizes 8 and 16.

Default uninstrumented release `bench_steps` retired 35,710,525,508 →
35,715,125,100 instructions (+0.01%) with identical digest, 115,897 steps
and 512 uncapped games. `bench_search` retired 658,034,533,703 →
657,715,915,493 (−0.05%) with identical action counts at all 120 decisions,
score digests, simulation totals and zero cap hits. Peak RSS stayed below
48 MiB in all full-recipe and curated runs. Raw results, the trace comparison
and the separate scan instrumentation are in `.cache/mtg711-perf/slice13/`.

All 121 debug mana tests, the layer binding check and the FIN fixture at every
size passed. On `47520ae595`, `uv run --no-sync python scripts/verify_plan.py
run --base d8cd13abf2` passed in 231.836 seconds (3 conformance, 354 rules,
2,596 card, 40 vector and 235 Python tests).

### Performance review, pass 3 — keep Slice 13 and test the scan direction

Slice 13 met the pass 2 target against `ac7d593615`. The paired full-recipe
runs above agree on savings of about 3.9% at size 8 and 7.5% at size 16.
The size-4 saving is smaller than the variation between pairs. The separate
size-16 trace shows where the work fell. The same 15,507 bound calls
visited 527,764 → 303,255 source slots and took 3.99 → 2.28 ms in the scan.
The curated slice comparison measured +0.01% instructions for steps and
−0.05% for search.

Review head `8f5a69c68c` has the engine tree of `5f2e7f6d0d`. The five FIN
recipes at 4, 8 and 16 reproduced all 279 slice 12 work rows and their
aggregate digest. This includes every offered action count, the six Blitzball
search witness digests and the 28 simulation cap hits on each postcombat row.
All 420 postcombat trace rows matched byte for byte, including the ordered
offers, pending choices, skips and state hashes. All 121 debug mana tests and
62 FIN card tests passed. The bounds test exercises both a modal source with
too few usable units and sufficient total mana missing the required color.

The same M4 Max ran the archived merge base `89052b7c38` and a fresh candidate
build with rustc 1.98.1 and locked default release settings. Both curated
workloads used trivial skipping and peaked below 37 MiB RSS.

| Workload | Merge-base instructions | Candidate instructions | Change | Matching behavior |
|---|---:|---:|---:|---|
| `bench_steps` | 35,439,057,552 | 35,691,022,463 | +0.71% | 512 games, 115,897 steps, zero capped, digest `3012881727928954212` |
| `bench_search` | 656,883,235,429 | 657,939,943,849 | +0.16% | All 120 action counts, three score digests and 8,448 / 7,168 / 6,656 simulations, zero cap hits |

Separate CPU samples again found `populate_permanents` in steps (34 leaf
samples) and `evaluate_board` and `priority_action_space` in search (39 each).
Those costs stay with the existing global `engine-performance` follow-ups.

**Iterate on the FIN postcombat payment scan.** From size 8 to 16 the seven
offers still produce 28 simulations. Witness calls grow 7,021 → 16,557
(2.36×), and slots visited by the bound grow 68,817 → 303,255 (4.41×).
The latter is 10.7 → 19.6 slots per bound call. The first sampling attachment
caught startup. Attaching during the driver's pre-search pause captured 99
search samples, 48 in `PaymentModel::witness` or its callees, including 14
in `cost_coverable` and 11 in `PaymentSearch::insert`. These counts locate
work in this checkpoint. The retired-instruction comparisons used separate
unsampled processes.

**Slice 14 target.** In `managym/src/flow/mana.rs`, try visiting sources in
reverse order only in `PaymentModel::cost_coverable`. The fixture in
`managym/examples/bench_states/fin.rs` adds the attacking legends before the
Towns and Ramens. The witness search also reserves early sources first.
Starting the optimistic sum from the other end may reach usable sources
sooner. Both bounds are monotone, and the witness must still try every
source and mode in the existing order. Measure visits and scan time at
4 / 8 / 16 against `5f2e7f6d0d`. Check positions with useful sources at the
front as well. Keep the probe only if full-recipe instructions fall without
a material regression on the other FIN recipes or curated pair, and all
witness digests and ordered traces match.

The paired slice runs are in `.cache/mtg711-perf/slice13/`. The review runs,
comparisons, samples and debug logs are in
`.cache/mtg711-perf/review-8f5a69c68c/`.

### Slice 14 — scan the remaining mana supply from the end

Slice commit `4ffa2b078d`. Pass start `234362fd8a` has the engine tree of
`5f2e7f6d0d`. The witness search reserves early sources first.
`PaymentModel::cost_coverable` now counts from the other end until the usable
total and color bounds both cover the cost. The source index still addresses
the same resource state and purpose-specific supply. A debug case where the
last source alone can pay {1} checks that the witness activates the first
source in its first mode.

On the M4 Max, each pair ran the complete release Blitzball recipe once per
build at a single size. The second pair reversed the launch order. Separate
postcombat traces counted source visits and timed the scan for the seven root
offers in four worlds.

| Size | Instructions, forward → reverse (second pair) | Change, first / second pair | Bound calls | Source visits, forward → reverse | Scan time, forward → reverse |
|---:|---:|---:|---:|---:|---:|
| 4 | 575,952,378 → 565,246,471 | −2.02% / −1.86% | 3,877 | 27,790 → 14,226 | 0.496 → 0.344 ms |
| 8 | 911,998,438 → 867,846,707 | −5.20% / −4.84% | 6,411 | 68,817 → 22,621 | 1.553 → 0.675 ms |
| 16 | 2,287,124,855 → 2,065,685,506 | −9.64% / −9.68% | 15,507 | 303,255 → 61,768 | 4.655 → 1.250 ms |

In a second layout, the Towns and Ramens entered before the attacking
legends. Forward → reverse visits were 26,026 → 13,873 at size 4, 67,081 →
24,365 at 8, and 299,293 → 53,292 at 16. Scan times were 0.481 → 0.322 ms,
1.110 → 0.513 ms, and 4.215 → 1.246 ms, respectively. Times are medians of
three postcombat traces per scan direction and layout. Wall-clock samples
varied on the shared host. All 420 ordered transitions in each layout matched
its own baseline byte for byte. On the standard board, source visits now grow
2.73× from 8 to 16, down from 4.41×. The witness search still makes 7,021 and
16,557 calls at those sizes.

All 279 work rows across the five FIN recipes matched, including the six
Blitzball search witness digests. Across sizes 4, 8 and 16 together, full
recipe instructions changed +0.01% for Vivi, −0.52% for Balthier and Fran,
+0.20% for Y'shtola and −0.38% for Cargo Ship and Freya. The locked default
release builds of `bench_steps` and `bench_search` changed +0.26% and −0.06%,
respectively. Both builds reproduced the 512-game step result, all 120 search
decisions' action counts, the three score digests and simulation totals. Peak
RSS stayed below 48 MiB for the full recipes and curated runs.

Run `bench_states blitzball-legendary-combat-and-realm-reborn --sizes 16`
from the locked default workspace release build with `--features benchmark`
to reproduce the largest board. The paired results, checkpoint driver
instrumentation and trace comparisons are in `.cache/mtg711-perf/slice14/`.

All 121 debug mana tests, the layer binding check and the FIN fixture at
every size passed. On `43b7908a4f`, `uv run --no-sync python
scripts/verify_plan.py run --base 234362fd8a` passed in 816.434 seconds (3
conformance, 354 rules, 2,596 card, 40 vector and 235 Python tests).

### Performance review, pass 4 — reverse scan on the FIN payment board

Slice 14 met the pass 3 target. Against `5f2e7f6d0d`, it retired 4.84–5.20%
fewer full-recipe instructions at size 8 and 9.64–9.68% fewer at 16. The
reversed launch order reproduced the saving. At 16 the same 15,507
postcombat bound checks visited 303,255 → 61,768 source slots. Putting the
Towns and Ramens first also reduced visits (299,293 → 53,292). Only the
standard layout has full-recipe instruction measurements. The four other FIN
recipes changed by −0.52% to +0.20% across sizes 4, 8 and 16 together.

All 279 work rows matched the preceding pass, including the six Blitzball
search witness digests. Across sizes 4, 8 and 16, the 420 ordered
transitions in each layout matched its own baseline byte for byte. The
debug verifier on this engine passed all 62 FIN card tests. All 121 debug
mana tests passed, including the case where the final source covers the
cost but the witness still activates the first source in its first mode.

The M4 Max ran the archived merge base `89052b7c38` and candidate
`4ffa2b078d` with rustc 1.98.1, locked default release builds and trivial
skipping. Review head `78cfab2693` has the same engine and semantic content
as the candidate. These runs used separate processes for CPU sampling.

| Curated workload | Base instructions | Candidate instructions | Change | Matching behavior |
|---|---:|---:|---:|---|
| `bench_steps` | 35,586,009,275 | 35,877,629,944 | +0.82% | 512 games, 115,897 steps, zero capped, digest `3012881727928954212` |
| `bench_search` | 661,259,925,536 | 663,057,429,101 | +0.27% | All 120 action counts and three full score digests, 8,448 / 7,168 / 6,656 simulations, zero cap hits |

Neither curated workload showed a speedup. Their samples again placed
`populate_permanents` at the top of the steps profile and
`priority_action_space` and `evaluate_board` at the top of search. Those
remain global `engine-performance` follow-ups. Rerunning the five FIN
recipes reproduced the aggregate digest
`1b2ad021f4bd806f68622faee01b3f5772ca707bac70878c128fd8fa00c6ef69`.

**Iterate on visited payment states.** At sizes 8 and 16 the postcombat
search scored the same seven offers over four worlds. Plans rose from 606
to 622, witness calls from 7,021 to 16,557 (2.36×), inserted states from
6,457 to 15,620 (2.42×) and per-cost source visits from 22,621 to 61,768
(2.73×). In the size-16 checkpoint profile, 42 of 89 search samples were
in the witness search, including 3 in `cost_coverable` and 13 in
`PaymentSearch::insert`. Five of those 13 caught the exact visited table
growing and rehashing its keys. The potential saving still needs a paired
instruction measurement.

**Slice 15 target.** In `managym/src/flow/mana.rs`, count capacity changes
and keys rehashed in `PaymentSearch::insert` on the Blitzball fixture in
`managym/examples/bench_states/fin.rs`. Try one bounded reservation when
the first small exact table fills, using the existing `GROWTH` threshold
to size it. Keep the equivalence threshold, key equality, search order and
returned witnesses intact. Compare with `4ffa2b078d` at 4 / 8 / 16,
including allocation bytes on small boards. Keep the change only if it
reduces full-recipe instructions, preserves both layouts' ordered traces
and all FIN digests, and clears the curated comparison. A reduction in
table growth alone would leave the performance case open.

The paired slice measurements are in `.cache/mtg711-perf/slice14/`.
The branch comparison, fresh FIN rows and CPU samples are in
`.cache/mtg711-perf/review-78cfab2693/`.

### Slice 15 — reserve the exact visited table when it first fills

Slice commit `3c701bb8c4`. Pass start `67d23fcc9e` has the engine and semantic content of `4ffa2b078d`.
The probe in `PaymentSearch::insert` lets the first table fill, then reserves
room for 16 exact keys on the next insertion. The table still classifies
sources at the same 16-state threshold. The ordered payment witnesses check
the effect on play.

The paired M4 Max runs used locked default workspace release builds. Each
instruction count covers one entire Blitzball recipe at one size. Allocation
counts and bytes sum one operation per layer at each of the two checkpoints,
using a separate `--allocations` run. The second pair reversed launch order.

| Size | Base → reservation instructions (second pair) | Change, first / second pair | Allocation calls, base → reservation | Allocation bytes, base → reservation |
|---:|---:|---:|---:|---:|
| 4 | 490,149,303 → 488,207,923 | −6.50% / −0.40% | 132,999 → 132,509 | 32,160,201 → 32,248,153 |
| 8 | 869,131,136 → 858,277,435 | −1.55% / −1.25% | 254,089 → 253,050 | 57,882,171 → 57,811,003 |
| 16 | 2,074,552,080 → 2,050,597,077 | −1.14% / −1.15% | 523,450 → 521,995 | 120,703,191 → 120,534,807 |

The first pair at size 4 had unusually high instruction counts. Two further
pairs in opposite orders measured −1.02% and −0.73%. Size 4 spent 87,952
more allocation bytes (+0.27%) across the two checkpoints, including 49,768
more for postcombat search. Sizes 8 and 16 saved 71,168 and 168,384 bytes.
The size-16 postcombat search saved 106,440 bytes over the same 28 simulations.

All 279 FIN work rows, the per-recipe digests and all six Blitzball search
witness digests matched slice 14. Across sizes 4, 8 and 16 together, the
other full recipes changed +0.08% for Vivi, −0.84% for Balthier and Fran,
+0.28% for Y'shtola and +0.37% for Cargo Ship and Freya.

The uninstrumented curated builds also matched. `bench_steps` retired
36,018,347,537 → 35,987,146,063 instructions (−0.09%) over the same 512
games and 115,897 steps, with zero capped games and digest
`3012881727928954212`. `bench_search` retired 664,440,048,303 →
662,072,401,896 (−0.36%). All 120 decision action counts, three score
digests, simulation counts and zero cap hits matched. These differences
are small relative to the measured Blitzball saving.

The checkpoint driver counted capacity changes around ordinary and
canonical exact-key insertions in `PaymentSearch::insert`. The growth
column excludes initial allocations and the separate equivalence rekey.
Each growth rehashes the keys already in that table.

| Layout | Size | Initial allocations (both) | Growths, base → reservation | Keys rehashed, base → reservation | Expanded states (both) |
|---|---:|---:|---:|---:|---:|
| Standard | 4 | 451 | 687 → 419 | 3,133 → 1,257 | 3,938 |
| Standard | 8 | 484 | 1,059 → 472 | 7,541 → 1,416 | 6,457 |
| Standard | 16 | 475 | 1,776 → 855 | 22,057 → 12,390 | 15,620 |
| Towns and Ramens first | 4 | 465 | 708 → 428 | 3,244 → 1,284 | 3,798 |
| Towns and Ramens first | 8 | 462 | 1,043 → 457 | 7,482 → 1,371 | 6,377 |
| Towns and Ramens first | 16 | 481 | 1,793 → 864 | 22,293 → 12,542 | 15,457 |

Across the three sizes, all 420 ordered transitions per layout matched that
layout's slice 14 trace byte for byte. Fewer rehashes explain a measurable
saving on the full recipe. The standard postcombat search still expands
2.42× as many states from size 8 to 16 for the same 28 simulations.

To reproduce the instruction and allocation columns, run the locked release
`bench_states` example with `--features benchmark` and
`blitzball-legendary-combat-and-realm-reborn --sizes N`, once for each size.
Use `/usr/bin/time -l` on the built binary for instructions and a separate
invocation with `--allocations` for bytes. Both builds used rustc 1.98.1
on the same M4 Max. Peak benchmark RSS was 47.2 MiB. The paired outputs,
trace driver and counter comparisons are in `.cache/mtg711-perf/slice15/`.

All 121 debug payment tests and the layer binding oracle passed (1.115 s).
The FIN debug fixture reached its choices at every size (0.167 s).
On `15c2033f7a`, `uv run --no-sync python scripts/verify_plan.py run --base
67d23fcc9e` passed in 1,061.623 seconds (3 conformance, 354 rules, 2,596
card, 40 vector and 235 Python tests).

### Performance review, pass 5 — keep the reservation and measure the whole-payment bound

Slice 15 met the pass 4 target. Against slice 14, the full Blitzball recipe
retired 1.25–1.55% fewer instructions at size 8 and 1.14–1.15% fewer at
16 across opposite launch orders. At 16, the standard postcombat search
rehashed 12,390 exact keys, down from 22,057. Size 4 traded 87,952 extra
allocated bytes (+0.27%) for fewer allocations. The review reran all five
FIN recipes and reproduced all 279 work rows and the aggregate digest
`1b2ad021f4bd806f68622faee01b3f5772ca707bac70878c128fd8fa00c6ef69`.
Each layout's 420 ordered transitions and three trace digests matched its
slice 14 files byte for byte. The debug logs cover all 121 payment tests,
the layer binding oracle, the FIN stress choices and all 62 FIN card tests.

The branch base `64e7b6478a` has the engine and content of the measured
`89052b7c38` base. Review head `57750b8f23` has the engine and semantic
content of `3c701bb8c4`. Both comparisons used the locked default release
builds on the M4 Max. Steps ran again in this review. Search uses the
completed pass 4 branch-base and slice 15 candidate runs.

| Curated workload | Branch-base instructions | Candidate instructions | Change | Matching behavior |
|---|---:|---:|---:|---|
| `bench_steps` | 35,488,209,647 | 35,674,393,187 | +0.52% | 512 games, 115,897 steps, zero capped, digest `3012881727928954212` |
| `bench_search` | 661,259,925,536 | 662,072,401,896 | +0.12% | All 120 action counts and all three score digests, 8,448 / 7,168 / 6,656 simulations, zero cap hits |

Neither curated result establishes a speedup. Separate candidate CPU
samples put `populate_permanents` first in steps (80 leaf samples), and
`evaluate_board` and `priority_action_space` first in search (76 and 70).
These remain global `engine-performance` follow-ups.

**Iterate on the Blitzball postcombat payment bound.** From size 8 to 16,
full-recipe instructions still grew 2.39× in the second pair. Postcombat
kept seven offers and 28 simulations while expanded payment states grew
6,457 → 15,620 (2.42×). A fresh size-16 checkpoint profile put 43 of 102
search samples in the witness solver. One caught a table rehash. Six
witness leaf samples landed in the inlined whole-payment source scan
(offsets 6456–6936 in the sampled binary). This scan totals gross usable
mana and net new mana across the board before comparing both with the amount
owed across pending costs. Each source's contribution is nonnegative.
Slice 14 shortened the separate color and quantity check for a single cost.

**Slice 16 target.** In `managym/src/flow/mana.rs`, count source visits by
`PaymentModel::source_bounds` from `witness`. Probe stopping that scan
once both accumulated bounds cover the pending debt. Keep exact totals for
`capture_priority_mana`, which publishes available supply. Measure the
full Blitzball fixture in `managym/examples/bench_states/fin.rs` against
`3c701bb8c4` at 4, 8 and 16 in opposite launch orders. Keep the probe if
retired instructions fall, both layouts preserve their ordered traces, and
the FIN digests, capture observations and curated checks hold. The saving
from this probe is unmeasured.

The review's steps pair, fresh FIN rows, CPU samples and matching witness
disassembly are in `.cache/mtg711-perf/review-57750b8f23/`.

### Slice 16 — stop counting sources once both payment bounds cover the debt

Slice commit `2aaaee4031`. The witness totals outstanding costs, pooled mana and saved outputs before
visiting sources. It counts from the end until both the gross usable supply
and the net new supply cover what is still owed. A filter can supply usable
mana while a different, restricted source supplies the net gain. The test
pays for the filter with that source in either order. Priority mana capture
continues to the end to record the full available supply.

On the M4 Max, each measurement ran the full locked release Blitzball recipe
at one size. The two triples used opposite launch orders. The pass started
at `d1535f1436`, after a sync that changed the card catalog. The slice 15
column uses the retained `3c701bb8c4` binary. The other baseline was
built from the unmodified pass start.

| Size | Slice 15 → candidate instructions, second triple | Change vs slice 15, first / second | Change vs synced start, first / second | Standard postcombat source visits, full → bounded | Towns and Ramens first, full → bounded |
|---:|---:|---:|---:|---:|---:|
| 4 | 483,923,249 → 458,908,163 | −10.24% / −5.17% | +3.49% / −5.16% | 39,885 → 4,404 | 38,433 → 4,380 |
| 8 | 852,673,047 → 773,499,086 | −9.27% / −9.29% | −9.28% / −9.32% | 117,413 → 5,047 | 115,876 → 5,337 |
| 16 | 2,040,842,181 → 1,693,984,255 | −17.01% / −17.00% | −17.01% / −16.99% | 540,258 → 21,796 | 531,498 → 17,564 |

Two more size-4 pairs against the synced start measured −4.52% and −5.22%.
Source visits count entries examined by the whole-payment bound in a
separate checkpoint trace. At size 16 the standard layout made 15,873 bound
calls and expanded 15,620 states for 28 simulations on both paths.

All 279 FIN work rows and all six Blitzball search witness digests match
both baselines. All recipe digests and 420 ordered transitions per layout
match the synced start byte for byte. Against slice 15, the sync had
already changed the aggregate recipe digests and the state hash in the
ordered traces. Every other trace field matched, including ordered
actions, pending choices and skipped decisions. The other FIN recipes
changed −0.17% (Vivi), +0.07% (Balthier and Fran), +0.01% (Y'shtola) and
−0.54% (Cargo Ship and Freya) against the synced start.

The locked, uninstrumented release builds showed little change on the
curated workloads. Steps retired 35,767,020,734 → 35,761,234,176
instructions (−0.02%) over 512 games and 115,897 steps. Search retired
657,438,889,079 → 657,624,058,415 (+0.03%). The step digest, all 120
action counts, three score digests and simulation totals match the synced
start and slice 15, with zero cap hits. Peak benchmark RSS was 47.2 MiB.

The 124 directed debug tests passed in 2.296 s, including payment witnesses,
the layer binding oracle and exact turn mana capture. The FIN fixture reached
its choices at every size in 0.204 s.

To reproduce the table, run the default workspace release build of
`bench_states` with `--locked --features benchmark` against
`blitzball-legendary-combat-and-realm-reborn --sizes N`, under
`/usr/bin/time -l` for N = 4, 8 and 16. Raw results, the two layout traces
and the scan counter are in `.cache/mtg711-perf/slice16/`.

At `700d57af3c`, the diff verifier passed against `d1535f1436` in
906.603 seconds (3 conformance, 358 rules, 2,603 card, 40 vector and
235 Python tests). This closes FIN engine tuning. MTG-783 owns the
remaining payment search growth as the board doubles.

### Performance review, pass 6 — advance to compress

Pass 5 asked whether a witness could stop counting mana sources once both
payment bounds covered the debt. At size 16, the standard Blitzball
postcombat search examined 21,796 sources across its bound checks, down
from 540,258. The full recipe retired 17.0% fewer instructions in both
launch orders. The review compared all 279 FIN work rows and their recipe
digests against the synced start (`d1535f1436`). Each layout also matched
all 420 ordered transitions and three trace digests byte for byte. The
directed debug checks covered gross and net mana coming from different
sources and the exact supply published by priority capture.

The review also compared the branch base (`7779223640`) with slice 16
(`2aaaee4031`). Review head `dc47c0e2ec` has the same engine and content as
slice 16. Both curated drivers used the default locked release build on the
same M4 Max. Host contention makes elapsed times unsuitable for this pair.

| Workload | Retired instructions, branch base → candidate | Change | Matching behavior |
|---|---:|---:|---|
| `bench_steps` | 35,432,399,656 → 35,939,817,983 | +1.43% | 512 games, 115,897 steps, zero capped, digest `3012881727928954212` |
| `bench_search` | 656,967,084,792 → 661,937,270,746 | +0.76% | All 120 action counts, all three score digests, 8,448 / 7,168 / 6,656 simulations, zero cap hits |

The gain is specific to Blitzball. Against the synced pass start, slice 16
moved curated instructions by −0.02% in steps and +0.03% in search.
Separate one-second CPU samples again put `populate_permanents` first
among engine functions in steps (16 leaf samples), and `evaluate_board`
and `priority_action_space` first in search (36 and 33). These results
give no new FIN-specific optimization target. The branch comparison and
profiles are in `.cache/mtg711-perf/review-dc47c0e2ec/`.

Doubling the board from 8 to 16 now costs 2.19× the full-recipe
instructions, down from 2.39×. The standard postcombat search still expands
6,457 → 15,620 states for seven offers and 28 simulations at each size.
MTG-783 owns that remaining growth in `managym/src/flow/mana.rs`, with
`managym/examples/bench_states/fin.rs` providing the reproduction.

## Review targets

Concept review 2 (`b634fec473`) met all Slice 8 targets and aligned all five shared mechanisms; Slice 9 fixed the step-start cost (CI `Engine Budget` passed, digests identical). Ship-review 1 (`6808b78c77`) iterated only for three CI regressions, now repaired in Slice 10 (`4f39a9b073`):

1. **Met locally.** Wastes is not in `format::basics()` and is refused in Limited pools while Constructed still admits it (`tests/training/test_format_legality.py`, `ogw` 7/7, `format` 8/8).
2. **Met locally.** `PublicBoard::same_position` folds `combat_phases`/`end_steps` across empty steps and still cuts on `additional_end_steps` (`public_facts` 31/31, including the new failing-on-old-comparison test).
3. **Met locally.** The Scene multiplicity gradient check runs in float64 and holds at seed 609 (pytest 77/77).

CI on PR #787 was running at the Slice 10 review commit `37dfeafa46`. The compress handoff above records the later local checks.

## Deferred findings

- **N1 Vivi width at absurd power** (*Drop* here): P+1 modes could exceed a policy action cap only above reachable power; `card-perf`'s `vivi-high-power-payment` shape checks it.
- **N2 `TriggerSubject::ByThisThisTurn { relation, predicate }`** (*Drop*): justified only when a third "…by this this turn" relation arrives; two arms cost nothing.
- **N3 legendary flag in `combat_damage_sources`** (*Drop*): sound single-card fact today; a future "dealt combat damage by a Ninja" card should carry the source's shown type line instead.

## Publish review

The publication sync (`57193b0551`) incorporates `main` at `0ceae02f9d`.
Only the shared scratch files conflicted. All 137 focused debug Rust checks
passed, including the FIN and Wastes cases, the 14 frozen semantic cases,
and Rust-to-JSON experience schema parity. After rebuilding the CPython
3.13 extension, 271 Python contract and policy checks and 15 Academy tests
passed, including the pinned v11 game and the authored match authority and
live/headless/persisted-replay comparison. The public API snapshot matched.
Academy's Svelte check and all 122 board tests passed.

- [XMage's Vivi tests](https://github.com/magefree/mage/blob/2fa03deedc0950efa2a41563ea01c86823962524/Mage.Tests/src/test/java/org/mage/test/cards/single/fin/ViviOrnitierTest.java) cover zero-power unaffordability, paying `{1}{R}` with `{R}{R}`, the cast trigger and the spent once-per-turn activation. The local Lightning Strike case checks those outcomes. The returned-Vehicle test adapts [XMage's bounced Crew case](https://github.com/magefree/mage/blob/2fa03deedc0950efa2a41563ea01c86823962524/Mage.Tests/src/test/java/org/mage/test/cards/abilities/keywords/CrewTest.java) and checks that even when another creature crews the returned Vehicle, its attack does not trigger Balthier and Fran.
- The FIN Ultima case and the existing `cr_725_end_turn` rules scenarios distinguish deaths before turn termination (discard the triggers) from deaths during its state-based actions (give priority during cleanup). This includes ending the turn again during that cleanup. These are local witnesses for the corresponding [Forge cleanup scenarios](https://github.com/Card-Forge/forge/blob/068513f95dba4820cd02d9c7c96581559f364fda/forge-gui-desktop/src/test/java/forge/gamesimulationtests/priority/EndTurnCleanupPriorityTest.java), not an upstream suite run or coverage of the Panglacial Wurm scenarios.
- The sync preserves main's three semantic-coverage CLI tests. Only the active semantic evidence path changes in `semantic_conformance_tests.rs`.
- The full diff verifier passed on `c2f9eed18d` against `6819b1f63e`. When main advanced to `cd80069563`, the sync retained Valakut's rules fix and its frozen receipts. The combined catalog regenerated the Academy openings without changing their offer labels, preserved the semantic corpus's 2,810-command count and all case outcomes, and preserved the authored match's summary and winner over 174 Commands and 1,050 viewer comparisons. The combined FIN, Valakut, end-turn and semantic Rust checks (94) and Academy, archive and public API checks (58) passed.

---

## Author synergies and cross-card interaction checks

1. **Izzet spells & variable mana shell (`Vivi Ornitier` + `Magic Damper` + `Overkill` + `Instant Ramen` + `Blitzball`):** Casting `Instant Ramen` or `Magic Damper` grows Vivi via noncreature cast triggers and pings each opponent (verifying Vivi's noncombat ping does NOT unlock `Blitzball`, while attacking with Vivi to deal combat damage DOES unlock `Blitzball`); pumped Vivi then pays `{U}`/`{R}` combinations for follow-up spells once per turn, and `Magic Damper` untaps a creature even with a stun counter without losing `+1/+1` + hexproof.
2. **Vehicles, Equipment & extra-combat shell (`Balthier and Fran` + `Cargo Ship` + `Freya Crescent` + `Genji Glove` + `Magic Damper`):** `Freya Crescent` taps for `{R}` to cast or equip `Genji Glove`; `Cargo Ship` taps for `{C}` to help pay `Equip {3}` (artifact source) or `Ring of the Lucii`; `Balthier and Fran` crews two `Cargo Ship`s (untapped with `Magic Damper`) and attacks alongside a `Genji Glove`-equipped creature in combat 1, stacking untap + multiple extra combats without extra main phases and verifying combat 2 does not re-trigger either card.
3. **End-step blink & turn-termination shell (`Y'shtola Rhul` + `Ultima` + `Dwarven Castle Guard` + `Undercity Dire Rat` + `Dragoon's Wyvern` + `The Fire Crystal`):** `Y'shtola Rhul` blinks `Dragoon's Wyvern` (creating a Hero) and schedules one extra end step that triggers `The Fire Crystal`'s delayed end-step sacrifice; casting `Ultima` destroys `Dwarven Castle Guard`, `Undercity Dire Rat`, and artifacts simultaneously, discards their death triggers, exiles itself from the stack, clears any scheduled additional end step, and jumps straight to cleanup.
4. **Towns & ramp shell (`PuPu UFO` + `Adventurer's Inn` + `Crossroads Village` + `Capital City` + 10 dual Towns + `Sabotender` + `A Realm Reborn` + `Wastes`):** `PuPu UFO` drops `Crossroads Village` (choosing a color before `Sabotender`'s landfall trigger goes on the stack) or `Adventurer's Inn` untapped at instant speed, then sets its base power to the locked Town count while keeping toughness 4; `A Realm Reborn` lets noncreature artifacts (`Instant Ramen`, `Ring of the Lucii`, `Genji Glove`) and `Wastes` tap for any color immediately while summoning-sick creatures wait.
5. **Tokens, resilience & huge-number shell (`The Crystal's Chosen` + `Moogles' Valor` + `Overkill` + `Coeurl` + `Malboro` + `Sephiroth's Intervention`):** `Moogles' Valor` doubles board width with lifelink Moogles and gives all controlled creatures indestructible; `Overkill`'s `-0/-9999` still kills an indestructible creature via CR 704.5f while preserving exact signed `-9999` through layers, shared effects, learning tokens, and v11 tensors; `Sephiroth's Intervention` against an indestructible creature still resolves and gains 2 life (whereas hexproof from `Magic Damper` fizzles both parts).
