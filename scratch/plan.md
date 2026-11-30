# MTG-542 Plan: Close FRA Part 1 (`01_existing_composition` + `03_event_history`, 103 cards)

Base commit: `cef3a3206f699b0db14d31df1f3adf6258ea60ce`
Set ledger: `.lf/wave/coverage/research/standard-2026-11/sets/fra.jsonl`
Out of scope (owned by sibling Task MTG-543): `02_resumable_results_choices`, `04_cast_payment_permissions`, `05_loyalty_tokens_emblems`, `06_preparation`, `07_characteristics_identity`, `08_replacements_rules_procedure`.

## 1. Cohort Audit (against `managym/state/` and `managym/cards/`)

| Category | Count | Details |
|---|---:|---|
| Missing in `01_existing_composition` | 68 | 67 compose from today's types (+ 3 tokens, 3 reprints); 1 (`Solitary Cell`) needs filtered discard activation cost |
| Missing in `03_event_history` | 35 | 17 compose from today's types (+ 2 tokens); 18 need small shared event-history / trigger / predicate primitives |
| **Total buildable in MTG-542** | **103** | **0 cards blocked on another Task's authority** |
| Already defined in `lea.rs`, missing ledger metadata | 6 | `Unsummon`, `Plains`, `Island`, `Swamp`, `Mountain`, `Forest` — backfill `implementation` entries in `fra.jsonl` in Slice 8 (no card code changes) |

### Reprints (first-printing set modules + `managym/cards/src/reprints.tsv`)

| Card | First printing | Key | First-printing Scryfall ID | Card / test files |
|---|---|---|---|---|
| Last Gasp | `rav` | `rav.last_gasp` | `34e035b3-bd83-43a4-8f31-d2393d29cd94` | `managym/cards/src/rav.rs`, `managym/cards/tests/cards/rav.rs` |
| Blazing Crescendo | `one` | `one.blazing_crescendo` | `d6bfc16a-2871-40a4-b279-636b80491a06` | `managym/cards/src/one.rs`, `managym/cards/tests/cards/one.rs` |
| Yargle, Glutton of Urborg | `dom` | `dom.yargle_glutton_of_urborg` | `645cfc1b-76f2-4823-9fb0-03cb009f8b32` | `managym/cards/src/dom.rs`, `managym/cards/tests/cards/dom.rs` |

Add `fra` reprint entries for all three in `managym/cards/src/reprints.tsv` so `cards_printed_in("fra")` includes them.

### New Tokens (`managym/cards/src/tokens.rs`)

Existing FRA tokens already present: `token.cadet`, `token.heartwood`, `token.beast_4_4_g_trample`, `token.dragon_5_5_r_flying`, `token.treasure`. Five tokens remain:

| Token key | Printing / Scryfall ID | Printed characteristics | Used by |
|---|---|---|---|
| `token.thopter_1_1_c_flying` | `tmbs` `8f4e230e-f604-4803-9cbd-fd08d2863db4` | 1/1 colorless Artifact Creature — Thopter, Flying | Pia, Determined Rebuilder; Saheeli, Jewel of Avishkar; Saheeli, Consul of Oversight |
| `token.mowu` | `tfra` `5868190d-18f6-43b6-af83-9e0ef585687d` | Legendary 3/3 green Creature — Dog named "Mowu" (single-faced `tfra` printing; `gs1` printing is DFC `"Mowu // Mowu"`) | Jiang Yanggu, Never Alone |
| `token.sculpture_treasure` | `tfra` `a0fec445-c6fb-4ca2-b63f-1d608c418a22` | 1/1 colorless Artifact Creature — Sculpture Treasure, `{T}, Sacrifice this token: Add one mana of any color.` (summoning sickness applies per CR 302.6 because it is a creature) | Vraska, Soul of Stone |
| `token.lotus` | `tfra` `c59b7223-00a9-4c0d-896d-1cd463860c40` | colorless Artifact named "Lotus", `{T}, Sacrifice this token: Add three mana of any one color.` (`Effect::mana_choice(["WWW", "UUU", "BBB", "RRR", "GGG"].map(Mana::parse))`) | Kwia Vigorbloom |
| `token.angel_3_3_u_flying` | `tfra` `5165055a-89e1-471b-ac96-732e593c910b` | 3/3 blue Creature — Angel, Flying | Lyra, Tolarian Archangel |

---

## 2. Shared Primitive Designs (CR Ownership, Composition, Wire & Observation Shapes)

All additions are strictly additive: zero renamed/removed symbols, zero changes to frozen input versions, zero changes to existing serialized card digests or pinned pilot contracts (`tests/model/test_pinned_pilot.py`).

### P2. Turn History, Prior-Turn History & Lifetime Combat-Damage History (Slice 2)
- **CR ownership:**
  - CR 400.7 / CR 608.2h: Turn-scoped player history resets at turn end; "last turn" reads the immediately preceding turn's history (empty on turn 1). Permanent lifetime history ("hasn't dealt combat damage yet") belongs to the exact battlefield incarnation and resets only on zone change.
  - CR 701.22 / CR 701.25: Scry (count > 0) and completed surveil (even on an empty library) record turn history independently of whether any cards moved.
  - CR 120.2: Noncombat damage to a player counts only committed positive damage with `!combat` (prevented damage to 0 does not count).
- **Types & engine changes:**
  - `PlayerTurnHistory` (all `#[serde(default, skip_serializing_if = ...)]`):
    - `cards_from_library_to_graveyard: u32` (incremented in `zones.rs` when `object.is_card() && old_zone == Some(ZoneType::Library) && to_zone == ZoneType::Graveyard`, under `object.owner` — counts actual library-to-graveyard moves regardless of cause and excludes moves redirected to exile by replacements)
    - `scried: bool` and `surveilled: bool` (set in `zones.rs::emit()` on `GameEvent::Scried` / `GameEvent::Surveilled`)
    - `noncombat_damage_taken: u32` (incremented in `damage.rs` when `!combat && amount > 0` on `ProposedDamageTarget::Player(player)`)
  - `TurnState::previous_history: [PlayerTurnHistory; 2]` (`#[serde(skip_serializing_if = "is_default_history")]`): set to `std::mem::take(&mut self.history)` on turn rollover in `TurnState::advance_step_position()`. Gives direct prior-turn access to every `PlayerTurnHistory` fact without one-off flags.
  - `Permanent::dealt_combat_damage: bool` (`#[serde(skip_serializing_if = "std::ops::Not::not")]`): set to `true` in `damage.rs` when `combat && amount > 0` for the source permanent (`source.and_then(|obj| self.lookup_current_permanent(obj).ok())`); **never** cleared in `clear_turn_history()`, resets naturally on new `Permanent::new` (CR 400.7).
  - `HistoryTurn` enum (`ThisTurn`, `LastTurn`).
  - `EffectValue::CardsFromLibraryToGraveyardThisTurn(PlayerSelector)` and `EffectValue::CreaturesDiedThisTurn` (sum across both seats; existing `Condition::CreatureDiedThisTurn` stays untouched for pinned pilots).
  - `Condition::PerformedThisTurn { who: Actor, any_of: Vec<KeywordAction> }` (mirrors `TriggerCondition::Performs`; supports `Scry`, `Surveil`, `Discard`, bending, etc. via `PlayerTurnHistory`).
  - `Condition::DealtNoncombatDamage { who: Actor, turn: HistoryTurn }` (reads `history` or `previous_history`'s `noncombat_damage_taken > 0`).
  - `Condition::SourceDealtCombatDamage` (reads `source_permanent().is_some_and(|p| p.dealt_combat_damage)` in `statics.rs` / `layers.rs`; composes with `Condition::not(...)` for Ruric Thar, Magecrusher).
- **Wire / observation / Python / JSON surfaces:**
  - Append v11 `turn_state` columns:
    - `17: CARDS_FROM_LIBRARY_TO_GRAVEYARD => ("cards_from_library_to_graveyard", ValueLayout::COUNT)`
    - `18: SCRIED => ("scried", ValueLayout::FLAG)`
    - `19: SURVEILLED => ("surveilled", ValueLayout::FLAG)`
    - `20: NONCOMBAT_DAMAGE_TAKEN => ("noncombat_damage_taken", ValueLayout::COUNT)`
    - `21: NONCOMBAT_DAMAGE_TAKEN_LAST_TURN => ("noncombat_damage_taken_last_turn", ValueLayout::COUNT)`
  - Append v11 `permanent` column:
    - `62: DEALT_COMBAT_DAMAGE => ("dealt_combat_damage", ValueLayout::FLAG)`
  - Mirror `dealt_combat_damage` on `PermanentView` / `observation_json.rs` / `experience.rs` / `python/bindings.rs` (omitted when false where applicable), and expose `previous_history` / new `PlayerTurnHistory` fields through `observation_encoder.rs`, `state/hash.rs`, `interchangeable.rs`, `ability_description.rs`, and `observability.rs`.

### P3. Cast Target Matching, `TriggerCondition::AnyOf`, Blocker Triggers, `Except::Triggering`, and `DealDamageToPlayer::by` (Slice 3)
- **CR ownership:**
  - CR 601.2c / CR 603.2: Cast triggers checking spell targets inspect all announced `targets` of the `SpellCast` event; a disjunctive trigger ("an Equipment spell or a spell that targets a creature you control") fires at most once per qualifying event.
  - CR 509.1h / CR 509.4d: "Whenever a creature ... blocks" triggers once per blocking creature after blockers are declared, retaining the blocker as triggering object and its controller as triggering player.
  - CR 120.2: Noncombat damage dealt by another permanent ("that creature deals 1 damage to each opponent") uses that permanent as damage source (for lifelink, deathtouch, color, prevention, and damage-source triggers).
- **Types & engine changes:**
  - `SpellTargetFilter::TargetsMatching { player: Option<Actor>, permanent: Option<(Actor, Box<CardPredicate>)> }`: matches if any `Target` in `SpellCast::targets` is a `Target::Player(p)` accepted by `player` or a `Target::Permanent(id)` controlled by `actor` matching `predicate`.
  - `TriggerCondition::AnyOf(Vec<TriggerCondition>)`: indexed by the union of its children's `EventKinds`; emits at most once per `(event, source)` when any alternative matches; composes cleanly inside `OnceEachTurn`.
  - `CardPredicate::max_toughness: Option<i32>` (`#[serde(skip_serializing_if = "Option::is_none")]`, symmetric with `max_power`, read from effective toughness in `CharacteristicView` and printed toughness in `matches_printing_with_choice`).
  - `GameEvent::BlockersCommitted { blockers: Vec<PermanentId> }` (trigger-only via `emit_trigger_event` in `tick.rs` alongside `BlockersDeclared`, leaving `BlockersDeclared` wire/observation format untouched) + `TriggerCondition::Blocks { subject: TriggerSubject, per: Per }`, emitting `TriggerMember::Blocker(id)` with `triggering_player = permanent.controller`.
  - `Except::Triggering`: excludes the triggering permanent (`frame.context`), propagating `ContextRead::TriggeringObject` in `ability.rs` so `Condition::Compare` over `ObjectSelector::Each { except: Some(Except::Triggering), .. }.count()` works in both `intervening_if` and resolution.
  - `Effect::DealDamageToPlayer { player, amount, #[serde(skip_serializing_if = "Option::is_none")] by: Option<ObjectSelector> }`: mirrors `Effect::DealDamage::by`; when `None`, omits field on serialization and uses `frame.source_ref()` (zero change to existing serialized definitions).

### P4. `CardPredicate::entered_this_turn` and Filtered Discard Activation Cost (Slice 4)
- **CR ownership:**
  - CR 400.7 / CR 302.6: "entered this turn" reads the exact battlefield incarnation's `Permanent::entry_turn == game.state.turn.turn_number` (already tracked on `Permanent` and projected as v11 `ENTERED_THIS_TURN`).
  - CR 602.2b / CR 118.3: Paying a filtered discard cost ("Discard a legendary card") checks hand legality upfront in priority action generation and restricts payment-step hand candidates to matching cards.
- **Types & engine changes:**
  - `CardPredicate::entered_this_turn: bool` (`#[serde(skip_serializing_if = "std::ops::Not::not")]`): checked via `DerivedStatus::Live` (`permanent.entered_this_turn(game.state.turn.turn_number)`) and `BattlefieldFacts::entered_this_turn` for LKI; false off-battlefield.
  - `ActivatedAbilityDefinition::discard_filter: Option<CardPredicate>` (`#[serde(skip_serializing_if = "Option::is_none")]`): keeps existing `discard_card: bool` untouched for zero digest drift on existing cards.
  - `CostComponent::DiscardMatching(CardPredicate)`: preserves existing unit variant `CostComponent::Discard` in `record_vocabulary.rs` and `token_renames.rs`; `action.rs` checks at least one hand card matches `predicate`, `payment.rs` / `decision.rs` offer only matching hand cards, and commitment goes through `discard_batch` (firing `CardsDiscarded` and `ThisDiscarded`).

---

## 3. Mechanism-Ordered Build Slices

All slices target ~30–50 minutes each, ordered riskiest primitive first. Update `.lf/wave/coverage/research/standard-2026-11/sets/fra.jsonl` in each slice for the cards built in that slice. Defer `scripts/refresh_academy_fixtures.py` and `scratch/tour.yaml` updates until Slice 8.

### Slice 1 — Built in `835ca2337`. Simultaneous effect and cleanup discards, Tinybones, Titanbones, and Jiang Yanggu passed directed native checks. Attack-player-alone uses CR 506.6, and self-discard requires a visible or revealed source under CR 603.2f. The discard count occupies `player_turn_state` column 16 and is included in canonical state hashes. Slice 2 appends its history columns from 17. Branch-wide Academy fixture refresh and pinned-policy checks remain in Slice 8.

### Slice 2 — Turn history, prior-turn history & lifetime combat-damage history (8 cards)
- **Primitives:** P2 (`PlayerTurnHistory::{cards_from_library_to_graveyard, scried, surveilled, noncombat_damage_taken}`, `TurnState::previous_history`, `Permanent::dealt_combat_damage`, `HistoryTurn`, `EffectValue::{CardsFromLibraryToGraveyardThisTurn, CreaturesDiedThisTurn}`, `Condition::{PerformedThisTurn, DealtNoncombatDamage, SourceDealtCombatDamage}`, append-only v11 `turn_state` & `permanent` columns).
- **Cards (`managym/cards/src/fra.rs`, `03_event_history`):**
  1. `Cruel Calculations` (`fra.cruel_calculations`, `f76c4d8e-3e1f-4264-99af-1b8adb9a06be`) — `TargetClause(Player)` + `DrawCards { count: CardsFromLibraryToGraveyardThisTurn(TargetClause(0)) }`.
  2. `Surveillance Phantasm` (`fra.surveillance_phantasm`, `9df8a06d-c7de-49af-8c01-06dca3dfef4b`) — Defender, flying, vigilance; `AttacksDespiteDefender(PerformedThisTurn { You, [Scry, Surveil] })`; `{3}{U}: Surveil 1`.
  3. `Desperate Futurescribe` (`fra.desperate_futurescribe`, `cfaa3ebd-5c21-4e99-a0dd-8426d19b53a5`) — Flying; beginning of own combat `TargetClause { another: true, one(CreatureYouControl) }` + `If(PerformedThisTurn { You, [Scry, Surveil] }, +1/+1 counter, +1/+1 until EOT)`.
  4. `Proctor of Potential` (`fra.proctor_of_potential`, `cf0eec8c-0475-4050-8144-481a9bb13a0f`) — Own creature ETB surveil 1; graveyard `{W}{U}` return with finality counter, `condition: PerformedThisTurn { You, [Scry, Surveil] }`.
  5. `Darklight Phoenix` (`fra.darklight_phoenix`, `ec454979-3839-4be3-a34a-9d25482948ba`) — Flying, haste; `InGraveyard(BeginningOf(Combat, You))` with `intervening_if: Compare(CreaturesDiedThisTurn, Ge, 2)` returns `This` to battlefield.
  6. `Command the Stage` (`fra.command_the_stage`, `f3307da2-6dad-4ef2-9614-a7d34f38088e`) — Create `token.cadet`, then put +1/+1 counter on each `YouControl` Wizard token `Except::CreatedThisWay`; `InGraveyard(BeginningOf(Upkeep, AnyPlayer))` with `intervening_if: DealtNoncombatDamage { Opponent, LastTurn }` returns `This` to hand.
  7. `Grim Repriser` (`fra.grim_repriser`, `8295c48c-b4dd-4bc1-a206-04cf12b79bbd`) — Prowess; graveyard `{B}{R}` return with finality counter, `condition: DealtNoncombatDamage { Opponent, ThisTurn }`.
  8. `Ruric Thar, Magecrusher` (`fra.ruric_thar_magecrusher`, `eed83302-dc2c-45f4-a4bd-af9da51edef5`) — `CantBeCountered`, reach, vigilance, trample; `StaticKeywordGrant(This, Some(Not(SourceDealtCombatDamage)), Hexproof)`.
- **Focused test filter:**
  - `cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards fra::cruel_calculations fra::surveillance_phantasm fra::desperate_futurescribe fra::proctor_of_potential fra::darklight_phoenix fra::command_the_stage fra::grim_repriser fra::ruric_thar_magecrusher`
  - Plus `uv run --extra dev pytest tests/env/test_named_observation_layout.py tests/model/test_pinned_pilot.py -q` (after rebuilding extension if Python bindings change).
- **Constructed interactions:**
  - `Proctor of Potential` surveils a card to graveyard → enables `Surveillance Phantasm` to attack, upgrades `Desperate Futurescribe` to a permanent counter, unlocks a second `Proctor of Potential` in graveyard (even when surveil kept the card on top or library was empty!), AND increments `Cruel Calculations` ONLY for cards actually put into the graveyard from library (and not for a card redirected to exile by a replacement effect).
  - Noncombat burn on opponent's turn enables `Grim Repriser` immediately that turn AND triggers `Command the Stage` at the beginning of the next turn's upkeep (and does NOT trigger on turn 1 or after combat-only damage or fully prevented noncombat damage). `Command the Stage` excludes its newly created `Cadet` while buffing pre-existing `Cadet` tokens.
  - `Ruric Thar, Magecrusher` keeps hexproof across multiple turns after dealing **noncombat** damage or having combat damage prevented; loses hexproof permanently after dealing 1+ combat damage (to a creature, player, or planeswalker); flickering it creates a fresh incarnation with hexproof restored (CR 400.7).
  - `Darklight Phoenix` requires 2 creatures dying across either side; leaving the graveyard before resolution does not return a later incarnation.
- **Surfaces changed:** `managym/state/src/{ability,permanent}.rs`, `managym/src/flow/{damage,identity,interchangeable,layers,resolution,statics,turn,zones}.rs`, `managym/src/state/hash.rs`, `managym/src/experience.rs`, `managym/src/python/bindings.rs`, `managym/src/agent/{ability_description,observation,observation_encoder,observation_json,observation_layout}.rs`, `managym/cards/tests/cards/observability.rs`, `managym/cards/src/fra.rs`, `managym/cards/tests/cards/fra.rs`, `fra.jsonl`.
- **Obsolete symbols deleted:** None (pure addition).

### Slice 3 — Cast target filter, `TriggerCondition::AnyOf`, blocker triggers, `max_toughness`, `Except::Triggering` & `DealDamageToPlayer::by` (5 cards)
- **Primitives:** P3 (`SpellTargetFilter::TargetsMatching`, `TriggerCondition::AnyOf`, `CardPredicate::max_toughness`, `GameEvent::BlockersCommitted`, `TriggerCondition::Blocks`, `Except::Triggering`, `Effect::DealDamageToPlayer::by`).
- **Cards (`managym/cards/src/fra.rs`, `03_event_history`):**
  1. `Danitha, Sword of Hope` (`fra.danitha_sword_of_hope`, `d5cb9810-3c2d-4ae4-b8b6-0155ca3f47ad`) — First strike; `OnceEachTurn(AnyOf([Casts(You, Equipment), Casts(You, default, TargetsMatching { permanent: Some((You, Creature)) })]))` draws a card.
  2. `Danitha, Spear of Agony` (`fra.danitha_spear_of_agony`, `6489814b-3d10-423e-988c-324740d36748`) — First strike; `Casts(You, default, TargetsMatching { player: Some(Opponent), permanent: Some((Opponent, Creature)) })` puts +1/+1 counter on `This`.
  3. `Tetsuko Umezawa, Pursuer` (`fra.tetsuko_umezawa_pursuer`, `df818900-ce5e-4b0d-a927-c975cbef7eda`) — Double strike, prowess; `Blocks { subject: Matching(Opponent, Creature && any_of([max_power: 1, max_toughness: 1])), per: Object }` deals 1 to `TriggeringPlayer`.
  4. `Roiling Canopy` (`fra.roiling_canopy`, `db61361b-bd12-453e-abc2-bbe09b66e3d9`) — Enters tapped; `{T}: Add {G}`; `EntersTheBattlefield(you_control(Forest))` with `intervening_if: Compare(Each(YouControl, Forest, except: Triggering).count(), Ge, 5)` pumps target creature you control +3/+3 until EOT.
  5. `Ingris Stingerquill` (`fra.ingris_stingerquill`, `6471b135-33a8-4005-9a07-ebb74e0bf145`) — Flying; `Attacks(you_control(Creature), Object)` -> `DealDamageToPlayer { player: EachOpponent, amount: 1, by: Some(Triggering) }`; `{4}: Create Cadet, creatures you control gain haste until EOT`.
- **Focused test filter:**
  - `cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards fra::danitha_ fra::tetsuko_umezawa fra::roiling_canopy fra::ingris_stingerquill`
  - Plus `observability::every_effect_variant_reaches_the_learning_tokens`.
- **Constructed interactions:**
  - `Danitha, Sword of Hope` + `Danitha, Spear of Agony` with a multi-clause spell targeting both own creature and opponent's creature (both trigger once each; casting a second qualifying spell in the same turn triggers Spear of Agony again but NOT Sword of Hope; Equipment cast triggers Sword of Hope once).
  - `Tetsuko Umezawa, Pursuer` when opponent blocks with a 1/4, a 4/1, and a 2/2 (triggers on the 1/4 and 4/1, not the 2/2; uses current effective P/T after pumps/shrinks).
  - `Roiling Canopy` with 4 other Forests (does not trigger), 5 other Forests (triggers), and when one of the 5 other Forests is destroyed in response so only 4 other Forests remain at resolution (intervening-if fails at resolution, no pump).
  - `Ingris Stingerquill` with a lifelink creature attacking → the attacking creature is the damage source so its controller gains 1 life from lifelink (CR 120.2), whereas a non-lifelink attacker does not gain life even if Ingris itself has lifelink.
- **Surfaces changed:** `managym/state/src/{ability,predicate}.rs`, `managym/src/flow/{event,layers,resolution,tick,triggers}.rs`, `managym/src/agent/{ability_description,heuristic/knowledge}.rs`, `managym/cards/tests/cards/observability.rs`, `managym/cards/src/fra.rs`, `managym/cards/tests/cards/fra.rs`, `fra.jsonl`.
- **Obsolete symbols deleted:** None (pure addition).

### Slice 4 — `CardPredicate::entered_this_turn` & Filtered Discard Activation Cost (3 cards)
- **Primitives:** P4 (`CardPredicate::entered_this_turn`, `BattlefieldFacts::entered_this_turn`, `ActivatedAbilityDefinition::discard_filter`, `CostComponent::DiscardMatching`).
- **Cards (`managym/cards/src/fra.rs`, 2 `03_event_history` + 1 `01_existing_composition`):**
  1. `Gallia, the Merrymaker` (`fra.gallia_the_merrymaker`, `f27d50f0-d76e-4ce1-a8d9-d997af6a5b41`) — Haste; `OtherYouControl(Creature && with_counter)` have haste; `{1}{R}, {T}:` put +1/+1 counter on target creature with `entered_this_turn: true`.
  2. `Mabel, Valley Hero` (`fra.mabel_valley_hero`, `47abea4b-9848-48aa-bc1b-f04f4799e920`) — `EntersTheBattlefield(you_control(Creature))` -> put +1/+1 counter on target creature with `entered_this_turn: true` (can target any player's creature that entered this turn, including Mabel herself).
  3. `Solitary Cell` (`fra.solitary_cell`, `5142bbb6-194c-4b12-b11a-1a21c9fe81a6`) — ETB `TargetClause(one(PermanentOpponentControls(nonland && max_mana_value: 3)))` linked exile `UntilSourceLeaves`; `{1}, {T}, Discard a legendary card: Draw a card` (`discard_filter: Some(CardPredicate { supertype: Some("Legendary".into()), .. })`).
- **Focused test filter:**
  - `cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards fra::gallia_the_merrymaker fra::mabel_valley_hero fra::solitary_cell`
  - Plus `observability::every_effect_variant_reaches_the_learning_tokens` and `tests/model/test_record_coverage.py`.
- **Constructed interactions:**
  - `Gallia, the Merrymaker` + `Mabel, Valley Hero`: Mabel enters on turn T, puts a +1/+1 counter on herself (or an opponent's creature that flashed in this turn), immediately gaining haste from Gallia; on turn T+1 neither Gallia nor Mabel can target a creature that entered on turn T, but flickering a creature creates a new incarnation with `entry_turn == T+1` that IS legal.
  - `Solitary Cell` exiles an opponent's MV ≤ 3 nonland permanent and returns it when destroyed (does not exile if Solitary Cell leaves before its ETB resolves); its `{1}, {T}` draw ability is **not offered** when hand has only nonlegendary cards, offers ONLY legendary cards when hand has a mix, and discarding a legendary card (e.g. `Titanbones, Towering Heart`) fires both `Tinybones` and `Titanbones`'s self-discard trigger!
- **Surfaces changed:** `managym/state/src/{card,predicate}.rs`, `managym/src/flow/{action,decision,identity,interchangeable,layers,payment}.rs`, `managym/src/decision_context.rs`, `managym/src/agent/{ability_description,record_vocabulary}.rs`, `managym/cards/tests/cards/observability.rs`, `managym/cards/src/fra.rs`, `managym/cards/tests/cards/fra.rs`, `fra.jsonl`.
- **Obsolete symbols deleted:** None (pure addition).

### Slice 5 — Five new FRA tokens + remaining 17 composing `03_event_history` cards (closes `03_event_history` 40/40)
- **Tokens (`managym/cards/src/tokens.rs`):** `token.thopter_1_1_c_flying`, `token.mowu`, `token.sculpture_treasure`, `token.lotus`, `token.angel_3_3_u_flying`.
- **Cards (`managym/cards/src/fra.rs`, 17 cards):**
  1. `Germinate Recruits` (`fra.germinate_recruits`, `1b5d7d19-b32a-4786-ae9a-00da5e6658ad`) — Create `LifeGainedThisTurn(You)` `token.cadet`s.
  2. `Unflinching Hortimancer` (`fra.unflinching_hortimancer`, `63f82985-c9c2-4d0a-ac4f-560166bebd9f`) — Ward {1}; `when_you_gain_life` +1/+1 counter on `This`.
  3. `Apex Witchstalker` (`fra.apex_witchstalker`, `cd56f047-6bdc-4e83-8a7c-923ebad26302`) — Menace; `AnyOf([Enters(This), Dies(This)])` gain 2 life; basic landcycling {2}.
  4. `Master of Barbs` (`fra.master_of_barbs`, `4404d9d4-9cdd-4dad-a4f6-574d90db5052`) — Menace; `DealsDamage { Noncombat, any(default), Player(Opponent) }` -> own creatures +1/+0 until EOT.
  5. `Gardenize` (`fra.gardenize`, `930b89c3-4433-48de-829f-20fc3dbfced9`) — Own creature dies -> charge counter on `This`; beginning of your `FirstMain` -> add `{G}` × `This.property(Counters(Charge), Sum)`.
  6. `Greenhouse Propagator` (`fra.greenhouse_propagator`, `a56e0f91-b128-4693-a949-53cb403f4fbf`) — Another own creature enters -> gain 1 life; `{T}: Add {G}`.
  7. `Bloombrute` (`fra.bloombrute`, `6b804503-9c70-4b1f-bb13-a65fb6dd3ef8`) — `OnceEachTurn(GainsLife(You))` draw 1; `{4}{G}{W}` target creature gains trample & lifelink until EOT.
  8. `Denzilore Fatehold` (`fra.denzilore_fatehold`, `986f9e98-9d8d-428b-9187-860745cf3269`) — Flash, flying; `Performs(You, [Scry, Surveil])` -> +1/+1 counter on each creature you control.
  9. `Kwia Vigorbloom` (`fra.kwia_vigorbloom`, `2d6ff182-a853-4898-895b-072c89324ca7`) — Flying, vigilance, lifelink, ward {2}; `OnceEachTurn(GainsLife(You))` create `token.lotus`.
  10. `Solarium Sentry` (`fra.solarium_sentry`, `1ef12dcf-df50-4da6-8c4c-e2937ba9698e`) — `Casts(Opponent, max_mana_value: 2)` -> gain 2 life.
  11. `Koth of the Homestead` (`fra.koth_of_the_homestead`, `920703fd-2a2f-454b-8829-af8f2afda4f4`) — Landfall gain 1 life; Plains enters -> +1/+1 counter on target creature.
  12. `Lyra, Archangel of Dawn` (`fra.lyra_archangel_of_dawn`, `86a3866e-68a8-402c-baf0-1908e98e3995`) — Flying; `when_you_gain_life` -> +1/+1 counter on each Angel you control.
  13. `Saheeli, Consul of Oversight` (`fra.saheeli_consul_of_oversight`, `07572be0-6610-493c-a21e-14b78e9805c9`) — Flying; `OnceEachTurn(Performs(You, [Scry, Surveil]))` -> create `token.thopter_1_1_c_flying`.
  14. `Lyra, Tolarian Archangel` (`fra.lyra_tolarian_archangel`, `a5183681-447b-4023-91f7-00e9338f4417`) — Flying; each end step `intervening_if: CardsDrawnAtLeast(3)` -> create `token.angel_3_3_u_flying`; `{3}{U}{U}` -> `CreateDelayedTrigger(Whenever(DealsCombatDamage(This, AnyPlayer, Object)), EachMatch, ThisTurn, DrawCards(2))`.
  15. `Proft, Consulting Detective` (`fra.proft_consulting_detective`, `b8466593-40fe-4557-89b2-760c1c92087b`) — `Performs(You, [Scry, Surveil])` -> `OptionalPayment({2}, [put_counters(This, +1/+1, 1), DrawCards(1)])`.
  16. `Koth, the Geomancer` (`fra.koth_the_geomancer`, `54f64e95-5a97-4d7c-9939-7f33a3165562`) — Reach; landfall deal 1 to each opponent, `If(TriggeringMatches(Mountain), AddMana(R))`.
  17. `Edgar, Moonlit Sovereign` (`fra.edgar_moonlit_sovereign`, `dad6afc9-8505-4cdd-bf79-e9ba4670f2bb`) — Flash; your end step `intervening_if: Not(CastThisTurn(default))` -> two +1/+1 counters on `This`; `{4}{G}` -> +1/+1 counter on each `YouControl(Creature && with_counter)`.
- **Focused test filter:**
  - `cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards fra::germinate_ fra::unflinching_ fra::apex_witchstalker fra::master_of_barbs fra::gardenize fra::greenhouse_propagator fra::bloombrute fra::denzilore_ fra::kwia_vigorbloom fra::solarium_sentry fra::koth_ fra::lyra_ fra::saheeli_consul fra::proft_ fra::edgar_moonlit`
- **Constructed interactions:**
  - `Koth of the Homestead` + `Kwia Vigorbloom` + `Bloombrute` + `Germinate Recruits`: Plains enters → simultaneous Landfall + Plains triggers ordered; life gain fires `Kwia` (creates `Lotus`, sacrificed for 3 mana of one color) and `Bloombrute` (draws once, not twice on second life gain); losing life afterward does NOT reduce `Germinate Recruits` gross life-gained Cadet count.
  - `Denzilore Fatehold` + `Saheeli, Consul of Oversight` + `Proft, Consulting Detective`: one surveil triggers all three; second surveil triggers Denzilore and Proft (optional `{2}` payment) but NOT once-per-turn Saheeli.
  - `Koth, the Geomancer` + `Master of Barbs`: Mountain enters → Koth deals 1 noncombat damage (buffing team via Master of Barbs) and adds `{R}` (even if Mountain leaves before resolution via LKI); non-Mountain land deals 1 and adds no `{R}`.
  - `Lyra, Tolarian Archangel` activated twice in one turn stacks two independent delayed combat-damage draw-two triggers; end step creates `token.angel_3_3_u_flying` on either player's end step if controller drew ≥ 3 cards this turn.
- **Surfaces changed:** `managym/cards/src/{tokens,fra}.rs`, `managym/cards/tests/cards/fra.rs`, `fra.jsonl`.
- **Obsolete symbols deleted:** None (pure addition).

### Slice 6 — Composing `01_existing_composition` batch 1: W, U, B, and early R (24 cards, incl. 2 reprints)
- **Cards (22 in `fra.rs`, 1 in `rav.rs`, 1 in `one.rs`):**
  - **White (8):** `Fateshaper Aspirant`, `Flickering Hound`, `Generous Revival`, `Graft Surgeon`, `Memory Trap`, `Predictive Preparations`, `Shatterwing Pegasus`, `Surgical Precision`.
  - **Blue (7):** `Cryotheory Adept`, `Divining Duelist`, `Icy Reception`, `Perfected Theory`, `Precise Redaction`, `Sphinx of False Conclusions`, `Undulating Witness`.
  - **Black (6):** `Cast Away Doubt`, `Last Gasp` (`rav.rs` + `reprints.tsv`), `Multiply by Zero`, `Rampart Hunter`, `Rank Rat`, `Screeching Soulbreaker`.
  - **Red (3):** `Artifist Acumen`, `Blazing Crescendo` (`one.rs` + `reprints.tsv`), `Chandra's Emberling`.
- **Focused test filter:**
  - `cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards rav::last_gasp one::blazing_crescendo fra::fateshaper_ fra::flickering_ fra::generous_revival fra::graft_surgeon fra::memory_trap fra::predictive_preparations fra::shatterwing_ fra::surgical_precision fra::cryotheory_ fra::divining_duelist fra::icy_reception fra::perfected_theory fra::precise_redaction fra::sphinx_of_false fra::undulating_witness fra::cast_away_doubt fra::multiply_by_zero fra::rampart_hunter fra::rank_rat fra::screeching_soulbreaker fra::artifist_acumen fra::chandras_emberling`
- **Constructed interactions:**
  - `Multiply by Zero` / `Perfected Theory` + `Graft Surgeon` (base 0/0 with +1/+1 counter survives as 1/1; when Graft Surgeon dies with +1/+1 and stun counters, `PutCountersFrom` transfers every counter kind via LKI to optional target creature).
  - `Memory Trap` + `Flickering Hound` (flickering Memory Trap before its ETB resolves prevents linked exile; flickering a creature stolen by opponent returns it under its **owner's** control).
  - `Sphinx of False Conclusions` dies as a nontoken → creates a token copy; when that token copy dies, `intervening_if: TriggeringMatches(token: Some(false))` does NOT trigger.
  - `Icy Reception` mode 0 counters a legendary noncreature spell or nonlegendary creature spell unless `{3}` paid (suspends payment safely); `Blazing Crescendo` grants play permission (including playing an exiled land) through end of controller's next turn.
- **Surfaces changed:** `managym/cards/src/{fra,rav,one}.rs`, `managym/cards/src/reprints.tsv`, `managym/cards/tests/cards/{fra,rav,one}.rs`, `fra.jsonl`.
- **Obsolete symbols deleted:** None (pure addition).

### Slice 7 — Composing `01_existing_composition` batch 2: remaining R, G, and Multicolor spells/permanents (22 cards)
- **Cards (`managym/cards/src/fra.rs`):**
  - **Red (4):** `Craterclaw Colossus`, `Eardrum Rattler`, `Heartstring Puller`, `Skilled Battlecarver`.
  - **Green (8):** `Bestial Incursion`, `Flourishing Grapple`, `Restore with Empathy`, `Simulacrum Shaper`, `Sureshot Sower`, `Tethermage's Advantage`, `Vinelasher Adept`, `Wrecking Gecko`.
  - **Multicolor (10):** `Aerid Konstrari`, `Blessed Ghoul`, `Charge the Sanctum`, `Ferocity of the Hunt`, `Frostbite Pyromental`, `Konstrari Charm`, `Stingerquill Charm`, `Stinging Vitriol`, `Theorix Charm`, `Twisted Fates`.
- **Focused test filter:**
  - `cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards fra::craterclaw_ fra::eardrum_rattler fra::heartstring_puller fra::skilled_battlecarver fra::bestial_incursion fra::flourishing_grapple fra::restore_with_empathy fra::simulacrum_shaper fra::sureshot_sower fra::tethermages_advantage fra::vinelasher_adept fra::wrecking_gecko fra::aerid_konstrari fra::blessed_ghoul fra::charge_the_sanctum fra::ferocity_of_the_hunt fra::frostbite_pyromental fra::konstrari_charm fra::stingerquill_charm fra::stinging_vitriol fra::theorix_charm fra::twisted_fates`
- **Constructed interactions:**
  - `Flourishing Grapple` strips abilities (e.g. indestructible/deathtouch) from an opposing red or white creature/planeswalker BEFORE own creature deals power damage (and handles one target becoming illegal per CR 608.2b).
  - `Ferocity of the Hunt` on an opponent's creature or own creature → when enchanted creature dies, returns that exact card tapped under its owner's control (tokens cannot return per CR 111.7).
  - `Aerid Konstrari` activation creates a `Heartwood` token first, then reads updated artifact count (including that Heartwood) for `+X/+0`.
  - `Stinging Vitriol` targets opponent once, deals 2, reveals hand, controller chooses nonland card to discard (and fires `Tinybones` / `Titanbones` cleanly).
  - `Twisted Fates` destroys target nonland permanent and puts +1/+1 counters on each creature target player controls across two independent clauses; `Theorix Charm` mode 0 suspends counter-unless-`{2}` payment cleanly.
- **Surfaces changed:** `managym/cards/src/fra.rs`, `managym/cards/tests/cards/fra.rs`, `fra.jsonl`.
- **Obsolete symbols deleted:** None (pure addition).

### Slice 8 — Composing `01_existing_composition` batch 3: Artifacts & Legendary cycle + ledger backfill & branch-wide refresh (21 cards, incl. 1 reprint)
- **Cards (20 in `fra.rs`, 1 in `dom.rs`):**
  - **Multicolor & Colorless (4):** `Vigorbloom Charm`, `Afterthought Sentry`, `Archive Arbiter`, `Murmuring Volume`.
  - **Legendary cycle (17):** `Rescue Girl, First Responder`, `Arni, Humble Scribe`, `Hapatra, the Desert Frost`, `Ruric Thar, Biomagus`, `Yargle, Goliath of Otaria`, `Yargle, Glutton of Urborg` (`dom.rs` + `reprints.tsv`), `Arni, Renowned Champion`, `Kiora of Fire and Ashes`, `Pia, Determined Rebuilder`, `Samut, Hazoret's Champion`, `Jiang Yanggu, Never Alone`, `Marwyn, the Preserver`, `Yoshimaru, Scrappy Stray`, `Saheeli, Jewel of Avishkar`, `Vraska, Soul of Stone`, `Vraska, the Cutting Glare`, `Traxos, Scourge Eternal`.
- **Ledger backfill & branch-wide checks (deferred until this final slice):**
  - Backfill `implementation` entries in `fra.jsonl` for the 6 `lea.rs` cards (`Unsummon`, `Plains`, `Island`, `Swamp`, `Mountain`, `Forest`) so `01_existing_composition` is 93/93 and `03_event_history` is 40/40.
  - Run `scripts/refresh_academy_fixtures.py` (if Academy/protocol snapshots changed), `uv run python scripts/public_api.py check`, `uv run --extra dev pytest tests/model/test_pinned_pilot.py tests/model/test_record_coverage.py tests/env/test_named_observation_layout.py -q`, and full Rust `cargo test -p managym-cards --test cards fra::`.
- **Focused test filter:**
  - `cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards dom::yargle_ fra::vigorbloom_charm fra::afterthought_sentry fra::archive_arbiter fra::murmuring_volume fra::rescue_girl fra::arni_ fra::hapatra_ fra::ruric_thar_biomagus fra::yargle_goliath fra::kiora_of_fire fra::pia_determined fra::samut_ fra::jiang_yanggu_never_alone fra::marwyn_ fra::yoshimaru_scrappy fra::saheeli_jewel fra::vraska_ fra::traxos_`
- **Constructed interactions:**
  - `Ruric Thar, Biomagus` has **two** separate `Ability::prowess()` instances (each triggers independently on noncreature cast, giving +2/+2 total) plus opponent-target draw trigger (and ward/removal targeting it draws before resolving).
  - `Vraska, Soul of Stone` creates `Sculpture Treasure` artifact creatures with vigilance; summoning sickness blocks tapping a fresh Sculpture Treasure for mana on the turn it enters, whereas `Saheeli, Jewel of Avishkar` grants haste to Thopters and `Samut, Hazoret's Champion` grants haste to all own creatures (allowing immediate tap-sacrifice mana on Sculpture Treasure!).
  - `Vraska, the Cutting Glare` with ≥ 6 lands destroys opponent's permanent and opponent creates a Treasure even when the target is indestructible (still legal target); with 5 lands, intervening-if does not trigger.
  - `Jiang Yanggu, Never Alone` creates legendary `Mowu` (second copy triggers legend rule) and end-step untaps all tokens (creatures and noncreatures like Heartwood/Treasure/Lotus, consuming stun counters first per CR 122.1d).
  - `Traxos, Scourge Eternal` stays tapped during untap step; casting an artifact creature untaps it **once**, not twice.
  - `Yoshimaru, Scrappy Stray` ETB works both with 1 opponent creature chosen and with 0 chosen (up-to-one second clause).
- **Surfaces changed:** `managym/cards/src/{fra,dom}.rs`, `managym/cards/src/reprints.tsv`, `managym/cards/tests/cards/{fra,dom}.rs`, `fra.jsonl`, refreshed Academy/conformance fixtures if affected.
- **Obsolete symbols deleted:** None (pure addition).

---

## 4. Large-Board Stress Shapes for `card-perf`

When `card-perf` runs `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml`, exercise these existing states plus any compact new FRA recipe needed for uncovered mechanics:

1. **Mana-token flood (`duplicate-tokens`, `diverse-mana`, plus new compact recipe with `Vraska, Soul of Stone` / `Sculpture Treasure` & `Kwia Vigorbloom` / `Lotus` tokens at sizes `4,8,16`):**
   - `Sculpture Treasure` and `Lotus` each add a tap+sacrifice any-color (1 or 3) mana ability (`actions`, `step:cast`, `clone`, `observe`); check payment solver `calls` and `states` scale linearly.
2. **Life-gain / token creation burst (`mixed-life-gain`, `collector-food`, plus `Germinate Recruits` creating `N` `Cadet` tokens with `Proctor of Potential` / `Mabel, Valley Hero` / `Greenhouse Propagator` on board):**
   - Checks trigger indexing (`triggers`), resolution (`step:resolve`), and `observe` at sizes `4,8,16`.
3. **Blocker-trigger & cast-target trigger fanout (`triggers`, plus compact recipe with `N` copies of `Tetsuko Umezawa, Pursuer` vs `N` 1/1 blockers, and `N` copies of `Danitha, Spear of Agony` / `Danitha, Sword of Hope` on targeted spell cast):**
   - Checks `step:block` (`BlockersCommitted` + `max_toughness` / `any_of` matching) and `step:cast` (`TriggerCondition::AnyOf` + `SpellTargetFilter::TargetsMatching`) scale linearly without rescanning non-matching sources.
4. **Simultaneous multi-card discard (`blast-discard`, plus `Tinybones, Pocket Nuisance` + `DiscardHand` / multi-card `Decision::Discard` at sizes `4,8,16`):**
   - Verifies `Decision::Discard`'s `selected` vector and `CardsDiscarded` batch trigger avoid quadratic trigger or offer growth.
5. **Intervening-if board count on ETB (`Roiling Canopy` + `N` Forests entering) & static keyword grants (`diverse-statics`, `duplicate-creatures` with `Ruric Thar, Magecrusher`, `Samut`, `Marwyn`, `Gallia`, `Surveillance Phantasm`):**
   - Verifies `Except::Triggering` board-count evaluation and `characteristics` layer rebuilds stay linear.
6. **Graveyard & hand activation enumeration (`graveyard-routes`, `profile-hand`, plus `Solitary Cell` with mixed legendary/nonlegendary hands of size `4,8,16`):**
   - Verifies `priority_card_ability_actions` (`Grim Repriser`, `Proctor of Potential`, `Blessed Ghoul`, `Cryotheory Adept`, `Sureshot Sower`, basic landcycling) and `CostComponent::DiscardMatching` feasibility probes stay linear.

---

## 5. Author's Synergies & Key Cross-Card Interaction Checks

- **Discard synergy engine:** `Tinybones, Pocket Nuisance` + `Titanbones, Towering Heart` + `Jiang Yanggu, Alone` + `Solitary Cell` + `Stinging Vitriol` + `Garruk, Veiled Butcher` (`-3`). Checks simultaneous batching (1 trigger for Tinybones on multi-card discard), self-discard under exile replacement, turn discard counting, and filtered legendary discard cost.
- **Scry/Surveil synergy engine:** `Proctor of Potential` + `Surveillance Phantasm` + `Desperate Futurescribe` + `Denzilore Fatehold` + `Saheeli, Consul of Oversight` + `Proft, Consulting Detective` + `Cruel Calculations`. Checks instruction history vs actual library-to-graveyard card movement (including replacement redirection and empty-library surveil).
- **Noncombat damage & prior-turn engine:** `Koth, the Geomancer` + `Ingris Stingerquill` + `Master of Barbs` + `Grim Repriser` + `Command the Stage` + `Screeching Soulbreaker`. Checks damage source identity (lifelink on attacker via `DealDamageToPlayer::by`), current-turn vs prior-turn noncombat damage rollover, and prevention to 0.
- **Life-gain & token engine:** `Koth of the Homestead` + `Greenhouse Propagator` + `Kwia Vigorbloom` + `Bloombrute` + `Unflinching Hortimancer` + `Lyra, Archangel of Dawn` + `Germinate Recruits` + `Jiang Yanggu, Never Alone`. Checks gross life gained vs net life change, once-per-turn quotas, Lotus 3-of-one-color payment, and end-step untapping of noncreature tokens with stun replacement.
- **Artifact / counter / entered-this-turn aggro:** `Gallia, the Merrymaker` + `Mabel, Valley Hero` + `Vraska, Soul of Stone` + `Saheeli, Jewel of Avishkar` + `Samut, Hazoret's Champion` + `Aerid Konstrari` + `Craterclaw Colossus` + `Pia, Determined Rebuilder` + `Edgar, Moonlit Sovereign`. Checks exact-incarnation `entry_turn`, summoning sickness on creature mana tokens (`Sculpture Treasure`), and artifact counts including freshly created tokens.
