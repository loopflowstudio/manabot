# MTG-582 Plan — VOW 6: 50-card commons tail, slow lands & reprint batch

Part of the Innistrad: Crimson Vow closure (MTG-576 / MTG-648, Wave 3).

## Cohort audit (50 cards)

Every card was checked directly against `managym/state/src/`, `managym/src/flow/`, `managym/cards/src/`, `reprints.tsv`, `boosters.tsv`, and Scryfall Oracle text + first-printing metadata.

### 1. Already defined with VOW printing metadata (8)

All eight already exist under their first-printing set file and already carry `vow` in `reprints.tsv` (for non-VOW first printings), `boosters.tsv`, and `managym/tests/fixtures/scryfall_cards.json`:

- **Adamant Will** (`dom.adamant_will`, `dom.rs`)
- **Valorous Stance** (`frf.valorous_stance`, `frf.rs`)
- **Hero's Downfall** (`ths.heros_downfall`, `ths.rs`)
- **Undying Malice** (`vow.undying_malice`, `vow.rs`)
- **Abrade** (`hou.abrade`, `hou.rs`)
- **Sure Strike** (`bfz.sure_strike`, `bfz.rs`)
- **Halana and Alena, Partners** (`vow.halana_and_alena_partners`, `vow.rs`)
- **Evolving Wilds** (`roe.evolving_wilds`, `roe.rs`)

Slice 4 verifies their existing definitions and VOW printing rows (no duplicate definitions).

### 2. Compose directly from today's native rules types (38)

**Earlier first printings (3)** — authored in their first-printing set file, with `vow` printing rows added to `reprints.tsv` and `boosters.tsv`:

- **Bramble Armor** (`mid.bramble_armor`, `mid.rs`, `621b58aa-c809-4baf-b2c8-3a46969598d7`)
- **Crushing Canopy** (`xln.crushing_canopy`, `xln.rs`, `a66b0e45-e585-44f3-8d2b-e887330ba138`)
- **Mulch** (`sth.mulch`, `sth.rs`, `4cf9e9a9-325a-4010-acb8-1406adcaeca9`)

**VOW first printings (35)** — authored in `vow.rs`:

- White (3): **Arm the Cathars** (`2004a20c-e434-4691-8ef2-740846ce6a51`), **Piercing Light** (`54cc4e2b-1497-4788-afb4-9e42b7683b5a`), **Sanctify** (`880e071a-6d6c-41c4-b2eb-c9e6626d0c7f`)
- Blue (4): **Dreadlight Monstrosity** (`16345278-7565-406b-a958-835081082bc8`), **Scattered Thoughts** (`dc5c6675-6e0f-427d-9399-a6e7fc6215f1`), **Serpentine Ambush** (`b8214b1c-29f8-4986-89ac-2d7fc929edf3`), **Thirst for Discovery** (`1ea179e9-9c0d-46c1-9ee8-60be68e1f79c`)
- Black (3): **Bleed Dry** (`3db65755-f104-4de9-bcc9-0a4a7bc66b51`), **Courier Bat** (`4d9a8dc7-1ee9-4731-bd72-3d02f4e7c6c4`), **Persistent Specimen** (`f7baf973-3202-4fea-8861-a4a5ec228640`)
- Red (7): **Ancestral Anger** (`5dee47ab-d603-4346-97f4-a25dc3f47765`), **Daybreak Combatants** (`8697a861-0f67-4ed3-bed8-f264fc78565e`), **End the Festivities** (`bec748e6-7245-4a71-aeee-cefed8346948`), **Flame-Blessed Bolt** (`b1771a8f-7bea-4bb0-9949-566ee6613b93`), **Frenzied Devils** (`b7912206-6de3-4085-b5f6-a2e90ea55b90`), **Kessig Flamebreather** (`303ad78a-b02a-44dc-afe6-7f95781a5062`), **Pyre Spawn** (`80255777-de00-4ffa-a8a0-f522bf4198fb`)
- Green (10): **Bramble Wurm** (`8f16f137-4ceb-469c-a381-e575d58f456b`), **Crawling Infestation** (`0ab55dae-5393-4356-9f81-66d6ea5d23c0`), **Dawnhart Disciple** (`c4bb669c-155e-4002-ba55-7e901760c0e8`), **Massive Might** (`3a5cd50b-4825-4d85-b0f9-e2a51d2a7df1`), **Reclusive Taxidermist** (`10edf37a-ee35-491d-b83a-39035f7df65a`), **Retrieve** (`9e997f78-22a2-4b66-ac10-1adc9a72ce3b`), **Spiked Ripsaw** (`241e95ec-b630-4492-be1d-f66aa19889e5`), **Spore Crawler** (`628dbc4c-3640-44a9-8439-873103989409`), **Toxic Scorpion** (`4cfca481-cf2d-435d-b4b6-07b1fe2a8e5d`), **Witch's Web** (`0d021207-76be-4bc9-bb71-df991a04d8d8`)
- Multicolor (1): **Vilespawn Spider** (`6ad9ae64-6526-4747-9b0c-77d113f58c33`)
- Artifacts (2): **Honored Heirloom** (`d3390e4d-9137-40ff-b998-bdb19c90b7d5`), **Lantern of the Lost** (`c2303f11-2c82-44d5-893a-8e71dece7746`)
- Slow lands (5): **Deathcap Glade** (`d5523659-98a8-4ae2-9ec7-d77e7352c374`), **Dreamroot Cascade** (`eb604455-c411-414d-a2ef-e7567ee86a4d`), **Shattered Sanctum** (`ad44c9aa-eb8f-4200-8dfe-2af728d80083`), **Stormcarved Coast** (`299f1dee-b3d7-472b-aa0b-2f9b46a96da5`), **Sundown Pass** (`8f3fddd7-ede4-41c7-a645-a6af298a3d35`)

Note: **Crawling Infestation** and **Vilespawn Spider** reuse the existing `token.insect_1_1_g` token in `managym/cards/src/tokens.rs` (no new tokens needed). **Thirst for Discovery** composes via `Effect::draw_cards(3)` + `Effect::OptionalPayment { cost: PaymentCost::DiscardMatching(Box::new(CardPredicate::basic_land())), if_paid: vec![], if_declined: vec![Effect::Discard { what: ObjectSelector::You, count: 2 }] }` (verified in `decision.rs:2264` and `payment.rs:1743`: `DiscardDuringResolution` uses `DiscardCause::effect`, offers each basic land plus Decline, and skips straight to Decline under `skip_trivial` when no basic land is in hand). **Dreadlight Monstrosity** composes via `ActivationRestrictions.condition = Some(Condition::compare(ObjectSelector::ZoneMatching { except: None, zone: ZoneType::Exile, owner: Actor::You, predicate: CardPredicate::default() }.count(), CompareOp::Ge, 1))`. **Arm the Cathars** composes via three `TargetClause`s (clauses 1 and 2 using `TargetRelation::DistinctFromEarlier` and `TargetRequirement::up_to(1, TargetSpec::Creature)`) plus `Effect::until_end_of_turn(ObjectSelector::AllTargets, Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])))`. **End the Festivities** composes via `Effect::Simultaneously` over `DealDamageToPlayer(EachOpponent, 1)` and `DealDamage(1, Each(OpponentsControl, creature_or_planeswalker()))` (both bind `EventBinding::Damage { result: None }`). **Mulch** composes via `Effect::Reveal { what: LibraryTop(4) }` + `Move(Matching(CardsThisWay, Land), Hand)` + `Move(Matching(CardsThisWay, nonland()), Graveyard)`. **Scattered Thoughts** composes via `Effect::SelectCards { from: LibraryTop(4), min: 2, max: 2, effects: [Move { unrevealed: true, what: Selected, to: Hand, .. }, Move(Unselected, Graveyard)], if_declined: [Move(Unselected, Graveyard)] }`. **Retrieve** composes via two `TargetRequirement::up_to(1, GraveyardCardYouOwn { .. })` clauses + `return_to_hand(AllTargets)` + `exile(This)`.

### 3. Waiting on a small shared primitive (4) — built in Slices 1–3

None requires a new major rules authority; each extends an existing closed vocabulary cleanly (and Slice 2 deletes two redundant symbols):

- **Boarded Window** (`vow.boarded_window`, `vow.rs`, `f02cf94c-94d3-4c4c-a7ae-b4d48ef5b14e`) — needs `PlayerTurnHistory::damage_taken` / `TurnCount::DamageTaken` and `StaticScope::AttackingYou(CardPredicate)` (Slice 1).
- **Screaming Swarm** (`vow.screaming_swarm`, `vow.rs`, `3c9faf98-11bb-4407-aec9-d0d43dbaba34`) — needs `LibraryEnd::FromTop(u8)` and `TriggerMember::AttackBatch` in `triggers.rs::event_amount` (Slice 2).
- **Cartographer's Survey** (`vow.cartographers_survey`, `vow.rs`, `b9a41cfc-f329-4e69-a785-835f69c7d2ba`) — needs `LibraryEnd::BottomRandom` on `Effect::Move` so `SelectCards` puts up to two lands onto the battlefield tapped simultaneously and puts the unselected remainder on the bottom in a random order (Slice 2).
- **Syncopate** (`ody.syncopate`, `ody.rs`, `b7850794-4c85-4844-a461-650cd4eaec93`) — needs `{X}` substitution from `frame.x` and `exile: bool` on `Effect::CounterUnlessPays` (Slice 3).

### 4. Waiting on an authority another Task owns (0)

None.

---

## Shared mechanisms

### 1. Per-turn player damage dealt (`PlayerTurnHistory::damage_taken` + `TurnCount::DamageTaken`) and defender-scoped static (`StaticScope::AttackingYou`)

- **Comprehensive Rules**:
  - CR 120.3 / CR 119.7: damage dealt to a player is distinct from life lost; damage dealt while life totals can't change still counts as damage dealt, prevented damage does not, and paying/losing life without damage does not.
  - CR 603.4: intervening-if condition ("if you were dealt 4 or more damage this turn") is checked both at the beginning of each end step and on resolution.
  - CR 506.3 / CR 508.5 / CR 613.1g: a creature attacking a planeswalker (or battle) you control is not attacking *you*; layer 7c P/T modification applies only while the creature's combat defender is the static source's controller.
- **Single engine owner**:
  - Turn damage counter: `managym/src/flow/turn.rs` (`PlayerTurnHistory::damage_taken: u32`) written exclusively by `managym/src/flow/damage.rs` (`Game::commit_damage`, `ProposedDamageTarget::Player` arm) and read through `TurnCount::DamageTaken` (`managym/state/src/ability.rs`).
  - Defender-scoped static: `StaticScope::AttackingYou(CardPredicate)` in `managym/state/src/card.rs`, evaluated exclusively in `managym/src/flow/layers.rs` (`LayerBoard::apply_static_scope` / `static_scope_applies_to`) against `CombatState::defender(id) == Some(AttackTarget::Player(source_controller))`.
- **Wire & observation shapes**:
  - `PlayerTurnHistory::damage_taken` (`#[serde(default, skip_serializing_if = "crate::state::is_zero")]`): appended as column `28: DAMAGE_TAKEN => ("damage_taken", ValueLayout::COUNT)` in `managym/src/agent/observation_layout.rs` (append-only v11; `managym/src/python/observation_batch/archive.rs::earlier_archive_layout` truncates at `turn_state::DAMAGE_TAKEN` so existing v11 archives restore with 0 and pinned pilots stay green). Exposed in `managym/__init__.pyi`, `managym/experience.py`, `managym/experience_projection.py`, `academy/ui/src/lib/types.ts`, `protocol/*-v1.schema.json`, `manabot/semantic/text_observation.py`, and `managym/src/agent/ability_description.rs`.
  - `StaticScope::AttackingYou(CardPredicate)`: serialized as a new enum variant on `StaticScope`; no new observation column, no change to `CardPredicate` or existing cards' learning tokens.
- **Peer engine precedents**:
  - **Phase**: Tracks per-turn damage events in `crates/engine/src/types/game_state.rs` (`state.damage_dealt_this_turn: VecDeque<DamageRecord>`, CR 120.1 snapshot) and filters attackers by defender in `crates/engine/src/game/filter.rs` (`FilterProp::Attacking { defender: Some(ControllerRef::You) }`, `attacking_defender_matches`, regression tests `attacked_you_this_turn_scopes_to_caster_defender` and `attacking_defender_matches_source_chosen_player`).
  - **Forge**: Uses `Affected$ Creature.attackingYou` in `forge-gui/res/cardsfolder/b/boarded_window.txt` backed by `forge-game/src/main/java/forge/game/card/CardProperty.java` (`L1511: property.equals("attackingYou") -> combat.isAttacking(card, sourceController)`, distinct from `attackingYouOrYourPW` at `L1527`). However, Forge's `boarded_window.txt` uses `SVar:X:Count$LifeYouLostThisTurn` — a known rules shortcut that fails CR 120.3/119.7 on life loss vs damage, even though `Player.java` separately tracks `damageReceivedThisTurn` (`L2588`).
  - **XMage**: Uses `BoardedWindowFilter` extending `FilterAttackingCreature` (`Mage.Sets/src/mage/cards/b/BoardedWindow.java`) checking `CombatGroup.getDefenderId().equals(playerId)` (explicitly excluding planeswalkers), and `DamageDoneWatcher` (`Mage/src/main/java/mage/watchers/common/DamageDoneWatcher.java`, `watcher.damageDoneTo(source.getControllerId(), 0, game) >= 4`) rather than life lost. No dedicated `BoardedWindowTest.java` was found in XMage.
- **Choice for managym**:
  - Adopt XMage/Phase's exact damage-dealt semantics (rejecting Forge's life-lost shortcut), but store one inline `u32` (`damage_taken`) on `PlayerTurnHistory` instead of Phase's `VecDeque<DamageRecord>` or XMage's per-turn `HashMap` watcher. That adds 4 bytes to `TurnState`, zero heap allocations per damage event, O(1) exact forks, and an append-only v11 observation column.
  - Place `AttackingYou(CardPredicate)` on `StaticScope` (matching `YouControl`/`OpponentsControl`/`Attached` and Forge's `attackingYou` scope) rather than widening `CardPredicate`, keeping `CardPredicate` controller-free and zero-cost on non-combat scans. Combat mutations already go through `GameState`'s `DerefMut` (`flow/game.rs:985`), invalidating `LayerBoard` automatically.
- **Affected workload & stress shape**: Combat steps with `Boarded Window` on the battlefield (zero cost when no `StaticScope::AttackingYou` static exists on board because `apply_static_scope` only runs for present statics). Linked stress shape: [`vow6-boarded-window-combat`](#stress-shapes).
- **Directed Rust tests**:
  1. `vow::boarded_window_shrinks_only_creatures_attacking_you_not_your_planeswalker`: P0 controls `Boarded Window` and a planeswalker; P1 attacks P0 with one 2/2 and P0's planeswalker with another 2/2. Assert the creature attacking P0 is 1/2 (deals 1 damage) while the creature attacking the planeswalker stays 2/2 (deals 2 loyalty damage).
  2. `vow::boarded_window_exiles_on_four_damage_not_life_loss_and_counts_locked_life`: Three sub-cases on end step: (a) P0 loses 4 life to a non-damage life-loss effect -> Boarded Window stays; (b) P0 takes 2 combat + 2 noncombat damage -> Boarded Window exiles at end step; (c) P0 controls a `LifeTotalCantChange` effect and is dealt 4 damage -> life stays unchanged, `damage_taken == 4`, Boarded Window still exiles; (d) prevented damage does not increment `damage_taken`.

### 2. General library placement (`LibraryEnd::FromTop(u8)` and `LibraryEnd::BottomRandom`, unifying `Effect::PlaceTargetInLibrary`)

- **Comprehensive Rules**:
  - CR 401.5: putting a card Nth from the top of a library places it with `N - 1` cards above it, or on the bottom if the library has fewer than `N - 1` cards (e.g., an empty library puts it as the sole card).
  - CR 401.4 / CR 608.2f: "put up to two land cards from among them onto the battlefield tapped. Put the rest on the bottom of your library in a random order" moves the selected lands onto the battlefield simultaneously and tapped, then randomizes the remaining looked-at cards onto the bottom without exposing an ordering decision to the player or leaving known bottom order.
- **Single engine owner**:
  - `LibraryEnd` in `managym/state/src/ability.rs`: extend `{ Top, Bottom }` with `FromTop(u8)` (1-based ordinal: `2` = second from top, `3` = third from top) and `BottomRandom`.
  - Placement execution in `managym/src/flow/resolution.rs` (`Effect::Move`), `managym/src/flow/zones.rs` (`place_library_arrivals` / `reorder_in_library`), and `managym/src/flow/decision.rs` (`place_library_order`).
  - Unification: replace `Effect::PlaceTargetInLibrary { second_from_top }` and `EventBinding::PlaceInLibrary { second_from_top }` with `Effect::put_in_library(ObjectSelector::Target(target), LibraryEnd::FromTop(2))` / `LibraryEnd::Bottom` inside `Effect::OwnerPutsIntoLibrary` (`resolution.rs:2559`), and delete both obsolete variants.
- **Wire & observation shapes**:
  - No new `Decision`, `ActionSpaceKind`, or observation column (`Decision::OrderLibrary` only ever runs for `Top`/`Bottom`, never `FromTop`/`BottomRandom`).
  - Retire `Effect::PlaceTargetInLibrary` and `EventBinding::PlaceInLibrary` in `managym/src/cards/token_renames.rs` (`None`, matching MTG-580's `CounterAbility` retirement) so pinned pilots remain valid.
  - Register `LibraryEnd::FromTop(2)` and `LibraryEnd::BottomRandom` in `managym/src/agent/record_vocabulary.rs`, `managym/src/agent/ability_description.rs`, `managym/src/flow/action.rs` (`"Second from the top"` mode label for `OwnerPutsIntoLibrary`), and `managym/cards/tests/cards/observability.rs`.
  - Keep `managym/src/flow/decision_group/mod.rs::LibraryEnd` strictly `{ Top, Bottom }` (ordering groups never receive `FromTop`/`BottomRandom`, using `TryFrom<StateLibraryEnd>`).
- **Peer engine precedents**:
  - **Phase**: Uses `LibraryPosition` in `crates/engine/src/game/effects/change_zone.rs` (`library_placement: Option<LibraryPosition>`) and `game/effects/put_on_top_or_bottom.rs` (`Effect::PutOnTopOrBottom { target, chooser, top_position }`, unifying self-tuck and target-tuck via `resolved_targets`), and `game/effects/dig.rs` (`enter_tapped`, `rest_destination`) with `game/library.rs` deterministic RNG shuffling.
  - **Forge**: Uses `ChangeZone | Destination$ Library | LibraryPosition$ 1` (0-based depth from top) in `forge-gui/res/cardsfolder/s/screaming_swarm.txt` (`ChangeZoneEffect.java:1357`), and `Dig | DigNum$ 7 | ChangeNum$ 2 | DestinationZone$ Battlefield | Tapped$ True | RestRandomOrder$ True` in `forge-gui/res/cardsfolder/c/cartographers_survey.txt` (`DigEffect.java:395, 455`).
  - **XMage**: Uses `player.putCardOnTopXOfLibrary(card, game, source, 2, true)` (1-based ordinal `2`) in `Mage.Sets/src/mage/cards/s/ScreamingSwarm.java`, and `LookLibraryAndPickControllerEffect(7, 2, FILTER_CARD_LANDS, PutCards.BATTLEFIELD_TAPPED, PutCards.BOTTOM_RANDOM, false)` in `Mage.Sets/src/mage/cards/c/CartographersSurvey.java` (`Mage/src/main/java/mage/constants/PutCards.java`). No dedicated VOW test files for these two cards were found in XMage.
- **Choice for managym**:
  - Extending `LibraryEnd` with `FromTop(u8)` (1-based, matching Magic text and XMage, with `debug_assert!(n >= 2)` or clamping `<= 1` to top) and `BottomRandom` lets `Effect::Move` own **every** library placement (self-tuck from graveyard, `OwnerPutsIntoLibrary` permanent tuck, and `SelectCards` unselected remainder onto bottom in random order).
  - Using `SelectCards { from: LibraryTop(7), predicate: Land, min: 0, max: 2, effects: [put_onto_battlefield(Selected, true), put_in_library(Unselected, BottomRandom)], if_declined: [put_in_library(Unselected, BottomRandom)] }` for `Cartographer's Survey` puts both chosen lands onto the battlefield **simultaneously** and tapped (fixing `LookAndSelect`'s one-at-a-time battlefield loop at `decision.rs:3609` without adding yet another flag to `LookAndSelect`), and reuses `place_library_order(..., random_order: true)` so the remainder is shuffled onto the bottom and `forget_library_order` clears viewer library-order knowledge.
  - Deleting `Effect::PlaceTargetInLibrary` and `EventBinding::PlaceInLibrary` removes a single-purpose target-only duplicate and simplifies `OwnerPutsIntoLibrary`.
- **Affected workload & stress shape**: Library placement on resolution and `SelectCards` over top-7 library prefixes (`skip_trivial` skips selection when 0 lands appear). Linked stress shape: [`vow6-survey-selection`](#stress-shapes).
- **Directed Rust tests**:
  1. `vow::screaming_swarm_tucks_second_from_top_and_handles_empty_library`: Activate Screaming Swarm's `{2}{U}` graveyard ability with (a) a 3-card library `[top, mid, bot]` -> new order is `[top, Screaming Swarm, mid, bot]` (draw 1 gets `top`, draw 2 gets `Screaming Swarm`); (b) an empty library -> Screaming Swarm becomes the only/top card (CR 401.5); also verify existing `OwnerPutsIntoLibrary` second-from-top tests (`tla`, `vow`, `fdn`, `fra`) stay green after deleting `PlaceTargetInLibrary`.
  2. `vow::cartographers_survey_puts_two_lands_in_tapped_simultaneously_and_bottoms_rest`: Top 7 contain 3 lands + 4 nonlands; choose 2 lands (including a slow land / landfall watcher) -> both enter tapped simultaneously in one batch, remaining 5 cards go to the bottom of the library (not top, not graveyard), library size drops by 2, and viewer loses known bottom order. Also test choosing 0 lands -> all 7 go to bottom in random order.

### 3. Attack-batch trigger count (`TriggerMember::AttackBatch` in `event_amount`)

- **Comprehensive Rules**: CR 508.3a — "Whenever you attack with one or more creatures, target player mills that many cards." The count ("that many") is the number of matching creatures declared as attackers when the ability triggered, even if some of those creatures leave the battlefield before the trigger resolves.
- **Single engine owner**: `managym/src/flow/triggers.rs::event_amount` — add `(_, TriggerMember::AttackBatch(attackers)) => attackers.len() as i32` right beside `(_, TriggerMember::Cards(cards)) => cards.len() as i32` (`triggers.rs:298`).
- **Wire & observation shapes**: None. `EffectValue::TriggeringAmount` and `PendingTrigger::triggering_amount` already exist and carry the bound `i32` into `EffectFrame::triggering_amount`. Zero schema, token, or observation changes.
- **Peer engine precedents**:
  - **Phase**: Computes attack counts from `GameEvent::AttackersDeclared { attacker_ids, .. }` in `crates/engine/src/game/triggers.rs` (`L23459`, `L23745` `TriggerCondition::AttackersDeclaredCount`).
  - **Forge**: `forge-gui/res/cardsfolder/s/screaming_swarm.txt` uses `T:Mode$ AttackersDeclared | ValidAttackers$ Creature.YouCtrl` with `SVar:X:TriggerObjectsAttackers$Amount` bound on the trigger event.
  - **XMage**: `Mage/src/main/java/mage/abilities/common/AttacksWithCreaturesTriggeredAbility.java` sets `VALUEKEY_NUMBER_ATTACKERS` (`"number_attackers"`) on the triggered effect at declaration time, read by `ScreamingSwarmValue` in `ScreamingSwarm.java`.
- **Choice for managym**: Direct 1-line completion of `event_amount` in `triggers.rs`. `TriggerMember::AttackBatch(matching)` already captures the exact matching attackers vector at trigger collection (`triggers.rs:1710`), so reading `matching.len() as i32` costs zero extra memory/allocations, preserves exact LKI count if attackers die before resolution (unlike `EffectValue::AttackingMatching` which recounts live attackers at resolution), and works identically across forks and replays.
- **Affected workload & stress shape**: Declare Attackers trigger collection when a batch attack trigger is on board. Linked stress shape: [`vow6-swarm-attack-mill`](#stress-shapes).
- **Directed Rust test**:
  - `vow::screaming_swarm_mills_declared_attacker_count_even_after_removal`: Attack with 3 creatures (including Screaming Swarm); opponent destroys one attacker with `Lightning Bolt` / `Murder` while the trigger is on the stack -> trigger still mills 3 cards (not 2), and attacking with 0 creatures does not trigger.

### 4. `Effect::CounterUnlessPays` with resolving `{X}` mana cost and `exile: bool`

- **Comprehensive Rules**:
  - CR 701.6a + CR 614.1a: "Counter target spell unless its controller pays {X}. If that spell is countered this way, exile it instead of putting it into its owner's graveyard." If the spell can't be countered (CR 101.2), it stays on the stack and is not exiled.
  - CR 107.3a: `{X}` in a spell's text takes the value announced for `X` when the spell was cast.
  - CR 118.5: even when `X = 0`, paying `{0}` is an optional payment; the spell's controller may choose to pay `{0}` (keeping the spell) or decline (countering and exiling it).
- **Single engine owner**:
  - `managym/state/src/ability.rs`: add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] pub exile: bool` to `Effect::CounterUnlessPays { cost: PaymentCost, exile: bool }` (matching `Effect::Counter { what, exile }`).
  - `managym/src/flow/resolution.rs` (`Effect::CounterUnlessPays` arm): bind `ManaCost.x` in `cost` from `frame.x` (adding `frame.x.max(0) * cost.x` to `generic` and clearing `x = 0`) before calling `CostComponent::resolving`, and record `(target, *exile)` on `PaymentProgress`.
  - `managym/src/flow/payment.rs` & `managym/src/flow/decision.rs`: carry `exile` alongside `counters_on_decline` so `Action::Decline` calls `self.counter_spells([object_id], suspended.frame.source(), if exile { ZoneType::Exile } else { ZoneType::Graveyard })`.
- **Wire & observation shapes**:
  - `exile: false` is skipped during serialization (`skip_serializing_if = "std::ops::Not::not"`), so all existing `CounterUnlessPays` definitions (ward triggers, `It'll Quench Ya!`, FRA counterspells) keep identical content digests and learning tokens.
  - Update `managym/src/agent/ability_description.rs`, `managym/src/agent/heuristic/knowledge.rs`, `managym/src/permanent_details.rs`, and `managym/cards/tests/cards/observability.rs` (add a witness with `exile: true` so the `exile` field token reaches `catalog_tokens()`).
  - No new `Decision`, `ActionSpaceKind`, or observation column.
- **Peer engine precedents**:
  - **Phase**: Separates `unless_pay: Option<UnlessPayModifier>` (`crates/engine/src/game/effects/mod.rs:31531`, with regression test `unless_pay_bare_x_threads_chosen_x_into_resolved_cost` at `L51677`) from `Effect::Counter { countered_spell_zone, .. }` (`crates/engine/src/game/effects/counter.rs:60`, CR 701.6a + CR 614.1a destination redirect, respecting `spell_cant_be_countered`).
  - **Forge**: `forge-gui/res/cardsfolder/s/syncopate.txt` uses `A:SP$ Counter | Destination$ Exile | UnlessCost$ X` with `SVar:X:Count$xPaid` handled in `forge-game/src/main/java/forge/game/ability/effects/CounterEffect.java` (`L51`, `L264-275`).
  - **XMage**: `Mage.Sets/src/mage/cards/s/Syncopate.java` uses `new CounterUnlessPaysEffect(GetXValue.instance, true)` (`Mage/src/main/java/mage/abilities/effects/common/CounterUnlessPaysEffect.java`, `boolean exile` field). No standalone `SyncopateTest.java` was found in XMage.
- **Choice for managym**: Mirror `Effect::Counter { what, exile }` and XMage's `CounterUnlessPaysEffect(..., exile)` by adding `exile: bool` to `Effect::CounterUnlessPays` and resolving `ManaCost.x` from `frame.x` in `resolution.rs`. This keeps `Game` and `PaymentProgress` compact (no separate modifier pipeline as in Phase), reuses the existing mana payment decision and `counter_spells(..., ZoneType::Exile)` path (which already enforces `CantBeCountered`), and preserves `skip_trivial` behavior when the opponent cannot pay `{X}`.
- **Affected workload & stress shape**: Mana payment feasibility when resolving `CounterUnlessPays` with dynamic `{X}`. Linked stress shape: [`vow6-syncopate-x-payment`](#stress-shapes).
- **Directed Rust test**:
  - `ody::syncopate_counters_and_exiles_unless_x_paid_and_respects_uncounterable`: Three sub-cases: (a) cast Syncopate with `X = 2`; opponent declines (or has `< 2` mana) -> target spell is countered and moved to exile (not graveyard); (b) cast Syncopate with `X = 2`; opponent pays `{2}` -> target spell remains on stack and resolves; (c) cast Syncopate with `X = 0` -> opponent may pay `{0}` (keeps spell) or decline (counters and exiles); (d) cast Syncopate targeting an uncounterable spell (`Howlpack Piper`) with `X = 1` and opponent declines -> spell is NOT countered and NOT exiled.

---

## Stress shapes

All five boards are in `managym/examples/bench_states/vow.rs` as `window-attack`, `syncopate-payment`, `survey-selection`, `swarm-attack` and `cathars-targets` (built in Slice 6, simplified: no planeswalker defender in `window-attack`; Syncopate counters its caster's own Gray Ogre so one seat acts throughout, with checkpoints `announce-x` and `pay-x`; `cathars-targets` checkpoints `target-1..3` offer N, N-1+decline, N-2+decline). Each scales by `size` for `card-perf`:

- `vow6-boarded-window-combat`: `Boarded Window` (N copies, seat 0) + opponent `Gray Ogre` (N attackers, seat 1, split between defending player and a planeswalker) reaching Declare Attackers -> Combat Damage; grows attacker and Boarded Window copy count (tests `LayerBoard` rebuilds and `StaticScope::AttackingYou` defender lookup; `LayerBoard` cache owned by `Game::derived`, invalidated on combat `DerefMut`).
- `vow6-syncopate-x-payment`: `Syncopate` (`X = N`) targeting an opponent's spell with N `Island`s and N `Honored Heirloom`s reaching `ActionSpaceKind::PayOrNot` / mana payment; grows mana-source count and `X` (tests `CounterUnlessPays` `{X}` resolution and mana-planner payment feasibility; mana-source view cached on `LayerBoard`).
- `vow6-survey-selection`: `Cartographer's Survey` with N lands (`Deathcap Glade`, `Stormcarved Coast`, basics) in the top 7 cards + `Crawling Infestation` / landfall watchers reaching `ActionSpaceKind::LookAndSelect` (`SelectCards`) and resolution; grows selectable land count `2..=7` and simultaneous battlefield entries (tests sequential selection branching, simultaneous tapped entry replacement evaluation, and `BottomRandom` shuffle).
- `vow6-swarm-attack-mill`: `Screaming Swarm` + N attacking creatures (with `Crawling Infestation` and `Dawnhart Disciple` on board) reaching Declare Attackers trigger collection and mill resolution; grows declared attacker count and simultaneously milled creature cards (tests `TriggerMember::AttackBatch` collection and `OnceEachTurn` gating on `PutIntoGraveyard` batches; trigger index cached on `Game::derived`).
- `vow6-arm-the-cathars-targets`: `Arm the Cathars` with N creatures on board reaching `ActionSpaceKind::ChooseTarget` across its three `DistinctFromEarlier` target clauses; grows legal creature target count `N` (verifies sequential O(N) offer enumeration per clause with no O(N^3) upfront combination growth).

### Performance check at `3be73844e`

The release `bench_states` run on an Apple M4 Max exercised all five boards at sizes 4, 8 and 16. Its 375 measurement rows produced digest `7b98f39ff102adea280416012e48521537109fa7477d3bbde43985ef88924377`.

| Board and operation | Unit | 4 | 8 | 16 |
|---|---|---:|---:|---:|
| Boarded Window, cold characteristics after the last attacker commits | instructions | 32,279 | 82,309 | 269,046 |
| Syncopate, select an X at `announce-x` | instructions | 493,510 | 1,395,761 | 4,695,917 |
| Syncopate, search at `announce-x` | payment calls / states | 1,009 / 650 | 6,306 / 4,560 | 28,700 / 21,533 |
| Cartographer’s Survey, commit the second land | instructions | 132,673 | 133,492 | 133,614 |
| Screaming Swarm, commit the last attacker | instructions | 95,087 | 111,040 | 152,644 |
| Arm the Cathars, select the first target | instructions | 58,224 | 81,177 | 140,857 |
| Arm the Cathars, search at the first target | instructions | 4,915,623 | 11,605,436 | 32,787,150 |

For per-operation instructions, a temporary copy of the example read macOS `proc_pid_rusage(getpid(), RUSAGE_INFO_V4, …).ri_instructions` at the two existing stopwatch boundaries and reported the median of three. It linked the candidate’s benchmark-enabled release library. All work counters, outputs and the digest matched the stock example. Setup and root forks are outside those boundaries.

Boarded Window rebuilt the characteristics board once at every size. With four times as many Windows and attackers, that rebuild took 8.3× the instructions. On Syncopate, the X announcement offered 13, 25 and 49 choices. Search made 52, 100 and 196 simulations, taking 19.4, 63.1 and 146.4 payment calls per simulation. Arm the Cathars offered N, N and N−1 actions across its three clauses. Its first-clause search ran 16, 32 and 64 simulations, with 0.31M, 0.36M and 0.51M instructions per simulation. The superlinear total is in search across the offered targets.

Survey’s seven-card look caps the board at seven lands. Committing the second land took 142,498 instructions at size 2 and 134,665 at size 7 (digest `6cf59ef773b245b5787ca650a2e552180afbef4805bd9e7314f13275969a3ff3`). Swarm found one attack trigger from two sources at all three sizes.

The curated benchmarks used identical drivers and default inputs. Both revisions were built on the same M4 Max with Rust 1.98.1 and `cargo build --release --locked --example bench_steps --example bench_search` using the default features. Each instruction count below is one complete binary invocation measured with `/usr/bin/time -l`.

| Curated benchmark | Base `cf973bfd1` | Candidate `3be73844e` | Change |
|---|---:|---:|---:|
| `bench_steps` | 36,645,271,478 | 36,278,988,131 | −1.00% |
| `bench_search` | 654,260,657,233 | 641,251,475,252 | −1.99% |

Both step runs finished 512 games in 117,146 steps with zero caps and digest `14376018159429316568`. Search reproduced the same full BLAKE3 score digests, action counts and simulation totals across all 40 decisions per seed, with zero cap hits.

| Search seed | Simulations | Budget digest | Full score digest (both revisions) |
|---:|---:|---:|---|
| 1 | 8,640 | 10922039126271956452 | `e4955bc8b7e09297bcc86f3a6f9f391cfd81fe7333f1e1d431b4110d4c88fe8a` |
| 2 | 7,360 | 8584956419611041454 | `ae1e20eb60e423777d2105a57cc675bf4449fb3c791e428a69d4a62b38c8e087` |
| 3 | 6,784 | 2451713630975542384 | `70c447c18e3c0622f63a2b85a784b155b01e49eab6472a7e98e6d3478300cc64` |

**Route to `optimize`.** Scope `engine-measure` to `window-attack` cold characteristics in combat, `syncopate-payment` X announcement and search, and `cathars-targets` aggregate search over the target clauses. Preserve the legal choices and their order. Any pre-existing shared search, layer or payment cost found during attribution belongs in an `engine-performance` Task.

### Engine profile at `d5a6b91b1`

The candidate has the same engine, cards and drivers as the card-perf measurement at `3be73844e`. The five stock VOW stress boards produced 375 rows and reproduced the combined digest above at sizes 4, 8 and 16.

A second run of the default, uninstrumented release binaries added wall times to the original instruction baseline. Both revisions used the same Rust toolchain and default features. Each timing covers one complete process under `/usr/bin/time -l`. All step and per-seed search digests, action counts, simulations and caps matched the original readings.

| Default workload | Base wall (s) | Candidate wall (s) | Base instructions | Candidate instructions | Change in instructions |
|---|---:|---:|---:|---:|---:|
| `bench_steps` | 14.70 | 27.71 | 36,717,862,461 | 36,287,820,056 | −1.17% |
| `bench_search` | 241.76 | 128.27 | 655,124,323,788 | 640,895,536,350 | −2.17% |

The host's one-minute load average reached 96. The wall times describe those runs only. A separate two-second `sample` of candidate `bench_steps` found 48 leaf samples in `Observation::populate_permanents`, 39 in `memmove` and 26 in `evaluate_board`. Both instruction comparisons support keeping curated performance work outside this card batch.

**Search attribution.** On the M4 Max, Instruments CPU Profiler sampled the stock release `bench_states` workloads. A temporary driver linked to the same benchmark-enabled library isolated the X announcement and the three target checkpoints. It ran the stock three samples per operation, with four worlds, one rollout and a four-step cap. Its 24 rows matched the stock work counters and outputs. Percentages below are inclusive shares of cycle-weighted samples inside the named search call. A sample can appear in both a caller and its callee.

| Search root | Samples | Where cycles went | Disposition |
|---|---:|---|---|
| Syncopate, announce X | 1,320 | 48% in `announce_x_action`, 48% in `legal_x_values`, 44% in `payment_sources` across all callers. Only 2% passed through `run_payment_frame`. | **Engine-performance follow-up.** Choosing one X rechecks the full affordable range before resolution. The same scan and mana-source enumeration exist at the base revision. Preserve every legal X and the first payment witness when investigating that shared cost. |
| Arm the Cathars, all three target clauses | 97 | 68% in `random_playout`, 41% in `layer_board`, 15% in `advance_target_selection`. At the first target, 16, 32 and 64 simulations requested 162, 316 and 631 board builds. | **Engine-performance follow-up.** The first-clause search rebuilt about ten boards per simulation at every size. Each board grew with the number of creatures, and search ran four simulations per offered target. The profile supports investigating shared playout and board construction. Keep the three full target choices and their order. |

**Boarded Window.** The CPU sample of the Window board put 44% of search cycles under `layer_board` and caught `instruction_range`, predicate matching and modifier application. For the much shorter cold read at `attacked`, a diagnostic release build bracketed three consecutive parts of the layer pass with `ri_instructions`. The first three rows report retired CPU instructions. Each is the median of three readings after subtracting the cost of an adjacent empty counter read. The last row counts engine instructions stored in the pass. The diagnostic reproduced the nine stock rows’ work and outputs and their digest `019655f4fd7c8b6756fc49c2c14b1821c387c3239b11d2d4c948c9ba5822eabd`.

| Cold read after declaration | 4 Windows × 4 attackers | 8 × 8 | 16 × 16 |
|---|---:|---:|---:|
| Construct recipient and modifier instructions | 10,477 | 40,437 | 162,478 |
| Choose effect application order | 2,544 | 8,563 | 30,792 |
| Bind and apply selected effects | 3,546 | 11,817 | 42,460 |
| Recipient and modifier instructions materialized | 16 | 64 | 256 |

**Slice 7 — done at `0ebc460c9`.** Equivalent fixed attacker modifiers share one instruction range per effective controller inside a single immutable layer batch. Each Window still applies in its own timestamp position. Dependency probes, the independent debug board and prospective entry evaluate their own recipients.

On the M4 Max, a temporary copy of `bench_states` read retired instructions at the existing cold-read stopwatch boundaries (median of three, with the same driver for both revisions). The nine Window rows agreed with the stock driver on work, outputs and digest. At size 16, one 16-entry range serves all 16 Windows. The stock recipe checks every Ogre's power is −14 after declaration, accounting for all 256 modifier applications.

| Cold characteristics at `attacked` | Start `37a647b63` | `0ebc460c9` | Change |
|---|---:|---:|---:|
| 4 Windows × 4 attackers | 32,350 | 26,070 | −19.4% |
| 8 × 8 | 82,472 | 50,240 | −39.1% |
| 16 × 16 | 269,158 | 123,102 | −54.3% |

The stock release `bench_states` reproduced the Window characteristics digest `019655f4fd7c8b6756fc49c2c14b1821c387c3239b11d2d4c948c9ba5822eabd` and the five-board, 375-row digest `7b98f39ff102adea280416012e48521537109fa7477d3bbde43985ef88924377`.

| Uninstrumented release, one process per revision | Start instructions | Candidate instructions | Change | Start / candidate wall seconds |
|---|---:|---:|---:|---:|
| `bench_steps` | 36,194,893,976 | 36,356,644,708 | +0.45% | 4.01 / 2.96 |
| `bench_search` | 641,031,365,005 | 647,339,765,177 | +0.98% | 139.73 / 76.43 |

The curated runs matched on all 117,146 steps across 512 games, every per-seed action count, simulation count and full search score digest, with zero caps. The gain is specific to the measured Window boards. Both curated instruction counts remain below the original pre-batch comparison at `cf973bfd1`. Shared X payment and playout costs retain their engine-performance disposition above.

### Performance review of Slice 7

The source at `ce2e2df6f` matches `0ebc460c9` throughout `managym/`. The five stock boards reproduced the 375-row digest above. Sharing the range delivered the planned 54.3% reduction at 16 Windows and 16 attackers. With both counts growing, the stock cold read still took 123,188, 369,032 and 1,261,848 retired instructions at sizes 16, 32 and 64. That board also applies N separate modifiers to N attackers, so its total alone cannot establish how much of the residual cost is avoidable.

The review repeated the default curated workloads on the same M4 Max with Rust 1.98.1 and the locked release build. The example sources and build features matched across revisions, with benchmark instrumentation disabled. Both runs reproduced the step digest and all three full search score digests above, including the per-decision action counts, simulation totals and zero caps. The two directed Boarded Window tests and all four debug `bench_states` tests passed at the reviewed revision.

| Workload | Start `37a647b63` instructions | Reviewed `ce2e2df6f` instructions | Change | Start / reviewed wall seconds |
|---|---:|---:|---:|---:|
| `bench_steps` | 36,199,921,930 | 36,445,246,253 | +0.68% | 5.33 / 26.39 |
| `bench_search` | 641,099,488,857 | 648,238,427,717 | +1.11% | 140.85 / 230.61 |

Both instruction increases repeated relative to the immediate optimization baseline. Both totals were still below the recorded pre-batch baseline. Host load exceeded 60 during the review, so the elapsed times do not establish a speed change. Three-second CPU samples of both search binaries put `evaluate_board` first by leaf count. A separate two-second sample of candidate steps put memory moves, permanent observations and layer evaluation among the busiest leaves. Those samples do not isolate the cause of the small curated increases. Carry this comparison into the next pass.

A temporary diagnostic kept **one Boarded Window** and declared all N Gray Ogres against its controller. It placed N additional Forests on either the attacking or defending side. Both positions rebuild one board, have the same number of views, and assert that every Ogre has power 1. The forest controller changes the position identity. Compare each position with itself across revisions. The figures below count retired instructions at the stock `characteristics` stopwatch boundaries, median of three, after the last attacker committed.

| Ogres and Forests | Forests with attackers | Forests with defender | Extra instructions | Extra on reversed run order |
|---:|---:|---:|---:|---:|
| 16 each | 39,523 | 38,347 | 1,176 | 1,412 |
| 32 each | 71,111 | 65,843 | 5,268 | 5,340 |
| 64 each | 145,095 | 124,420 | 20,675 | 20,848 |

For sizes 4, 8, 16, 32 and 64 together, the one-Window diagnostic digest was `aca08d3c86d1e8ae5bdf15af5768cbf9e7e0b3c4f0792ec2b22e43106a3493fe` with attacking-seat Forests and `26e35f9ab44cb5be5116c9a40bc788b7f977e2f34f2f9ab7f6c8a60a46e604f2` with defending-seat Forests.

At size 64, switching the Forests' controller before combat changed the one-Window reading by 206 instructions in the opposite direction. Removing the Window reduced the post-declaration difference to 63 instructions (108 in reverse order). The zero-Window control at size 32 had a 4.5–4.7k difference, so the intermediate point alone gives weak attribution. The size-64 result and the code identify a branch-specific cost. `Eval::instruction_range` in `managym/src/flow/layers.rs` calls `CombatState::defender` before checking the creature predicate. That method in `managym/src/flow/combat.rs` searches the attack list from the start. Each attacking-side Forest therefore adds N unsuccessful comparisons. Even with only attackers, their individual lookups revisit earlier entries.

**Slice 8 — done at `d39228750`, starting from `dc592f171`.** On a range miss, `Eval::instruction_range` marks the permanent slots attacking the source's effective controller in one walk of the combat declarations. Its existing battlefield traversal preserves recipient order, the controller and predicate checks, and the order of modifier applications. The directed test includes an idle Ogre alongside attackers at the player and at Ajani.

The one-Window diagnostic below uses the same retired-instruction counter, cold `attacked` checkpoint, three-sample median and Forest placements as the review above. The stock board has one Window per attacker. Positive deltas on small boards include the cost of allocating and filling the temporary slot vector.

| Ogres | One Window, attacking-seat Forests, base → candidate | One Window, defending-seat Forests, base → candidate | Stock Windows, base → candidate |
|---:|---:|---:|---:|
| 4 | 18,182 → 18,840 | 18,216 → 18,787 | 26,122 → 26,619 |
| 8 | 25,063 → 25,880 | 25,021 → 25,993 | 50,339 → 51,212 |
| 16 | 39,523 → 39,955 | 38,347 → 39,864 | 123,188 → 123,984 |
| 32 | 71,111 → 67,847 | 65,843 → 67,421 | 369,032 → 367,823 |
| 64 | 145,095 → 122,947 | 124,420 → 122,371 | 1,261,848 → 1,248,447 |

At size 64, the Forest-controller difference fell from 20,675 instructions to 576. The attacking-seat cold read used 15.3% fewer instructions. Stock size 64 used 1.1% fewer while retaining all 4,096 modifier applications. Both one-Window digests matched the review above. Stock Window characteristics at sizes 4 through 64 matched digest `7343f952c2cf2cda10ac7d2b68ae78a86da1a8c95c6675aa41f70a3f36890b67`. All 375 rows of the five stock recipes matched on work and output, including the combined digest `7b98f39ff102adea280416012e48521537109fa7477d3bbde43985ef88924377`.

| Default release workload | Base instructions | Candidate instructions | Change | Base / candidate wall seconds |
|---|---:|---:|---:|---:|
| `bench_steps` | 36,425,702,483 | 36,180,961,263 | −0.67% | 10.36 / 2.74 |
| `bench_search` | 647,474,945,447 | 641,379,012,955 | −0.94% | 80.08 / 71.23 |

Both uninstrumented runs matched on the step digest across 512 games and 117,146 steps, and every seed's action counts, simulation counts and full search score digest, with zero caps. Against the preceding review's pre-range-reuse baseline (`37a647b63`), the cumulative instruction changes were −0.05% for steps and +0.04% for search. Shared search and X payment retain their engine-performance follow-ups.

The source edits, both directed Window tests (77.84 s including build), four debug `bench_states` self-tests, the `bench_layers` payment test (105.39 s together including build), and paired release measurements survived the store cutover. The resumed pass verified the saved records row by row. `cargo check -p managym-cards` passed in 0.14 s.

### Performance review of Slice 8

Pass 1 isolated repeated defender lookups with one Window, N attackers and N Forests. Pass 2 visited the combat declarations once per recipient range. The reviewed head `c8b67cca0` has the same `managym/` tree as `d39228750`. Repeating the one-Window diagnostic in reversed Forest-seat order at size 64 gave 123,082 instructions with the Forests on the attacking side and 122,380 on the defending side. The 702-instruction difference confirms the earlier 576, down from 20,675 before the change. The attacking-side read costs about 15% less at size 64. At sizes 4 and 8 the temporary slot vector still costs several hundred instructions.

The stock cold read still grew superlinearly at 16, 32 and 64 Windows facing equally many attacking Ogres (124,033, 367,922 and 1,248,401 instructions). Doubling both counts quadruples the modifier applications. The recipe checked power −62 for every attacker at size 64. The shared dependency ordering in `Eval::next_effects` and modifier application in `Eval::apply` are identical to the synced branch base. Further work on those shared costs belongs with engine-performance, alongside the earlier X-payment and target-search findings.

Both Forest placements and the stock Window diagnostic reproduced their respective five-size digests. All 375 stock rows across the five VOW recipes matched the preceding pass on work and output. Both directed Window tests, all four debug stress tests and the layer payment test passed at the reviewed head, including the idle Ogre and planeswalker-defender cases.

The whole-batch comparison below uses the synced branch base `917c2a3c2`. Both revisions used the same M4 Max, Rust 1.98.1, locked release profile, feature set, curated decks and benchmark drivers. Separate three-second CPU samples of search found `evaluate_board` and `priority_action_space` among the five most frequent leaves on both revisions. The candidate steps sample also found priority and mana-trigger work. Host load exceeded 50, so the comparison uses instructions retired per complete process.

| Default workload | Base instructions | Reviewed head instructions | Change | Base / head wall seconds |
|---|---:|---:|---:|---:|
| `bench_steps` | 36,861,124,515 | 36,278,830,957 | −1.58% | 12.63 / 15.53 |
| `bench_search` | 655,412,707,410 | 644,822,385,963 | −1.62% | 128.14 / 336.59 |

Both arms reproduced the step digest `14376018159429316568` over 117,146 steps and 512 games. Every per-decision action count and all three full score digests matched the table above, with 8,640, 7,360 and 6,784 simulations and zero caps. **Advance.** The measurements rule out a net curated instruction regression on these workloads. The one-Window control rules out the repeated defender scan identified in pass 1. The remaining shared costs have no measured card-specific fix in this pass.

---

### Card performance after the catalog sync and selection changes

At `09b27cfbd`, the five stock release boards produced 375 rows at sizes 4, 8 and 16 with digest `f3b4008e0436f30fc9db48a96d084be6471b3ecfcbf48f59e58eb916e6eb8026`. A temporary copy of the driver read macOS retired instructions at the stock timing boundaries. Its median-of-three measurements reproduced every stock work counter, output and the combined digest.

| Board and operation | Unit | 4 | 8 | 16 |
|---|---|---:|---:|---:|
| Boarded Window, cold characteristics after attack declaration | instructions | 25,068 | 44,508 | 96,862 |
| Syncopate, commit an announced X | instructions | 505,946 | 1,397,405 | 4,718,002 |
| Syncopate, search at X announcement | payment calls / states | 1,009 / 650 | 6,306 / 4,560 | 28,700 / 21,533 |
| Cartographer’s Survey, commit the second land | instructions | 137,315 | 138,036 | 138,286 |
| Screaming Swarm, commit the last attacker | instructions | 90,701 | 111,580 | 157,450 |
| Arm the Cathars, commit the first target | instructions | 62,962 | 85,865 | 141,091 |
| Arm the Cathars, search at the first target | instructions | 4,939,847 | 11,616,230 | 33,077,711 |

The Syncopate search used 19.4, 63.1 and 146.4 payment calls per simulation. Arm the Cathars ran 16, 32 and 64 simulations at the first target, with 162, 316 and 631 board builds. Both reproduce the earlier superlinear search shapes. One cold Window rebuild covered 16, 64 and 256 modifier applications. Swarm found one attack trigger at each size. Survey looked at seven cards throughout, with four eligible lands at size 4 and seven at sizes 8 and 16.

A separate Survey run used 2, 4 and 7 eligible lands within the same seven-card look. Committing the second land took 151,489, 140,006 and 140,302 instructions. The six selection rows matched the stock driver, including digest `474ec7e2f5f56c6a59358756eb5785236c33829b59d099ccb8891856fa08cd31`.

Both curated binaries used the default workload on the same M4 Max, built with Rust 1.98.1 and `cargo build --locked --release --example bench_steps --example bench_search`. The drivers, Cargo profile and enabled features matched across revisions. Benchmark instrumentation was disabled. Each cell is one complete process measured with `/usr/bin/time -l`.

| Curated benchmark | Merge base `9b7f9d32d` instructions | Candidate `09b27cfbd` instructions | Change |
|---|---:|---:|---:|
| `bench_steps` | 40,698,801,813 | 37,035,041,156 | −9.00% |
| `bench_search` | 672,299,738,505 | 687,068,717,225 | +2.20% |

Both revisions finished 512 games in 117,146 steps with digest `14376018159429316568` and zero caps. Search matched every action count and full score digest in the three-seed table above. Each seed completed 40 decisions, with 8,640, 7,360 and 6,784 simulations respectively and zero cap hits.

**Route to `optimize`.** The curated search comparison crossed the 2% instruction threshold by 0.20 percentage points in one paired run. Scope `engine-measure` to confirming that `bench_search` delta and checking for branch-specific cost at Syncopate’s X announcement and Arm the Cathars’ target search. The previously attributed shared X-payment enumeration and playout board rebuilds belong in engine-performance Tasks.

### Engine measurement after the catalog sync

**No new optimization slice.** The +2.20% search instruction increase reversed on the repeat. The two VOW decision profiles traced their growth to the existing X-payment enumeration and playout board rebuilds.

The M4 Max repeat compared merge base `9b7f9d32d` with `782374941`, whose engine and drivers are identical to `09b27cfbd`. Both arms used the locked, uninstrumented CI release build with Rust 1.98.1. Wall times below cover the full processes. Peak RSS stayed below 35 MiB on the repeat.

| Workload | Earlier base / head wall (s) | Repeat base / head wall (s) | Repeat base instructions | Repeat head instructions | Change |
|---|---:|---:|---:|---:|---:|
| `bench_steps` | 40.34 / 12.96 | 5.28 / 4.47 | 36,916,703,822 | 36,917,071,384 | +0.001% |
| `bench_search` | 399.14 / 221.65 | 105.58 / 54.38 | 656,412,481,659 | 652,683,837,988 | −0.57% |

The repeat reproduced the step digest `14376018159429316568` over 117,146 steps and 512 games. All 120 search decisions matched the earlier runs on action counts, with identical per-seed simulation totals, budget and full score digests, and zero cap hits. Search recorded 1.27M / 2.63M involuntary context switches on the earlier base / head pair and 32,207 / 7,470 on the repeat. The wall times support no speed claim. Five-second CPU samples during seed 1 placed `evaluate_board` first by leaf count on both revisions (192 of 3,393 base samples and 187 of 3,422 head samples), followed by `priority_action_space` (130 and 172).

The five stock boards at sizes 4, 8 and 16 reproduced all 375 work and output rows and digest `f3b4008e0436f30fc9db48a96d084be6471b3ecfcbf48f59e58eb916e6eb8026`. For CPU Profiler, a temporary driver marked the existing four-world search call at the two named checkpoints. Its nine Syncopate and twelve Cathars search rows matched separate stock runs, including each board’s combined digest over scores and payment witnesses. The percentages below are inclusive, cycle-weighted shares inside the marked call.

| Decision | Sampled work | Engine-performance follow-up |
|---|---|---|
| Syncopate, announce X | Of 1,371 samples, 49% of cycles passed through `legal_x_values` and 46% through `payment_sources`. Resolution payment accounted for 2%. Payment calls per simulation rose from 19.4 to 146.4 across sizes 4–16. | The shared cast path rechecks the affordable range after one X is chosen. Preserve every legal X and the first payment witness in any investigation of that scan. |
| Arm the Cathars, first target | The 37-sample profile placed 79% of cycles in random playouts and 43% in `layer_board`. Stock counts give the more precise scaling measure. At 4, 8 and 16 targets, 16, 32 and 64 simulations rebuilt 162, 316 and 631 boards. | Larger boards cost more per rebuild, and four simulations run for every legal target. Keep shared playout and layer evaluation with engine-performance and preserve every target clause. |

### Performance review after the Hobbit sync

The preceding pass investigated a 2.20% curated search increase. Its repeat measured −0.57% and identified shared costs in X payment and random playouts. It proposed no engine change. The subsequent sync changed the engine and catalog, so those earlier binaries could not settle the comparison for the merged branch.

The review compared the synced base `b8dd286b3` and candidate `4f5e1d07b` on one M4 Max with Rust 1.98.1. Their curated drivers and decks were identical. Cargo recorded the same locked release profile and the same features (`default`, `fixtures`, `mimalloc`) on both sides. Host contention limits the wall-time evidence.

| Workload | Run | Base instructions | Candidate instructions | Change | Base / candidate wall seconds |
|---|---|---:|---:|---:|---:|
| `bench_steps` | Sampled | 36,384,311,503 | 36,752,777,779 | +1.01% | 8.33 / 8.61 |
| `bench_steps` | Reverse order, no sampler | 36,387,099,145 | 36,767,896,686 | +1.05% | 4.73 / 4.71 |
| `bench_search` | Sampled | 646,442,684,935 | 651,203,228,320 | +0.74% | 77.11 / 95.29 |
| `bench_search` | Reverse order, no sampler | 646,861,266,452 | 651,324,604,663 | +0.69% | 78.45 / 96.95 |

Both revisions completed 512 games and 117,146 steps with digest `14376018159429316568`. All 120 search decisions matched on action counts. Each seed reproduced its full score digest from the table above, with 8,640, 7,360 and 6,784 simulations and zero caps. Four-second search samples during seed 1 placed `evaluate_board` and `priority_action_space` first and second on both sides. One-second step samples put layer evaluation, permanent observations and memory moves in the top three on both sides.

The five VOW boards at sizes 4, 8 and 16 matched the previous pass on all 375 reported rows, including work counters, output summaries and payment witnesses. The combined digest, which also covers exact states and scores, changed with the sync to `067fb450dc8203aee499ca5db0784b6e7473a75ab3164bb7b5fe8607407b7f3a`. These rows establish scaling within the merged build. They do not establish a speedup across catalogs.

Syncopate's X announcement search visited 650, 4,560 and 21,533 payment states. Arm the Cathars rebuilt 162, 316 and 631 boards for 16, 32 and 64 first-target simulations. The previous CPU profiles traced these costs to shared X enumeration and playout layer evaluation. Boarded Window still applies one modifier per Window and attacker pair, giving 16, 64 and 256 applications. All three remain recorded for engine-performance.

All 14 directed debug tests passed on the merged engine. Eleven exercised the five board mechanics and the slow lands, including the planeswalker defender and the option to pay a zero tax. Three exercised hidden library selection, prefix resampling and a negative mana-value bound. The synced semantic receipts preserve all 14 case outcomes and 2,810 Commands. The authored match retained the actor and legal-action count at all 174 decisions. Only the offer labels at picks 24 and 66 changed. The candidate receipt records agreement across live, headless and replay at all 175 checkpoints and 1,050 viewer projection checks.

**Advance.** The earlier 2.20% search instruction increase did not recur. Both run orders did reproduce smaller instruction increases for steps and search. Search also took about 24% longer in both orders on the shared host, with 2.3–3.7% more elapsed cycles. The samples did not isolate a card-specific cause. A second run of the merged boards reproduced all 375 rows and their combined digest. The profiles and scaling checks supply no further card-specific optimization target. CI elapsed-time verification remains with the Engine Budget workflow.

## Cross-card interactions & synergies

Record and verify these multi-card interactions in `managym/cards/tests/cards/vow.rs` (in addition to each card's directed tests):

1. **Self-mill & graveyard engine (`Mulch` / `Vilespawn Spider` / `Screaming Swarm` + `Crawling Infestation` + `Reclusive Taxidermist` + `Retrieve` + `Persistent Specimen` + `Bramble Wurm`)**:
   - `Crawling Infestation` upkeep mill or `Mulch` puts multiple creature cards into graveyard during your turn -> `Crawling Infestation` triggers **only once** for the turn (creating one 1/1 green Insect token), `Reclusive Taxidermist` turns on its +3/+2 static at 4+ creature cards, `Vilespawn Spider` sacrifices itself (counting itself in graveyard on resolution!) for Insect tokens, `Retrieve` returns one creature + one noncreature permanent (e.g. `Spiked Ripsaw`) and exiles itself, and `Lantern of the Lost` / `Honored Heirloom` exile cards from graveyards (also turning on `Dreadlight Monstrosity`'s "own a card in exile" activation!).
2. **Spell-velocity & exile-on-death (`Kessig Flamebreather` + `Frenzied Devils` + `Ancestral Anger` + `Flame-Blessed Bolt` + `Bleed Dry` + `End the Festivities` + `Syncopate`)**:
   - Casting `Ancestral Anger` triggers `Kessig Flamebreather` (1 damage to opponent) and `Frenzied Devils` (+2/+2); second `Ancestral Anger` sees the first in graveyard (+2/+0 + trample); `Flame-Blessed Bolt` / `Bleed Dry` exiles `Spore Crawler` / `Pyre Spawn` instead of dying (preventing their dies triggers!).
3. **Combat, equipment & damage-threshold (`Boarded Window` + `Spiked Ripsaw` + `Bramble Armor` + `Piercing Light` + `Arm the Cathars` + `Witch's Web` + `Serpentine Ambush` + `Toxic Scorpion`)**:
   - `Boarded Window` shrinks creatures attacking you (not your planeswalker) by -1/-0; `End the Festivities` + combat damage totals 4+ damage dealt to you -> `Boarded Window` exiles itself at end step; `Spiked Ripsaw` sacrifices a Forest on attack to grant trample to equipped creature; `Serpentine Ambush` overwrites base P/T to 5/5 in layer 7b before `Bramble Armor`'s +2/+1 (making a 7/6 blue Serpent).
4. **Slow lands & ramp (`Cartographer's Survey` + VOW slow-land cycle + `Thirst for Discovery`)**:
   - `Cartographer's Survey` puts two slow lands onto the battlefield tapped simultaneously, then a third slow land played from hand enters **untapped** (controlling two or more other lands); `Thirst for Discovery` discards a basic land (1 card) vs declining to discard 2 cards (e.g. fueling `Reclusive Taxidermist` / `Vilespawn Spider` / `Crawling Infestation`).

---

## Build slices (mechanism-ordered, riskiest first)

### Slice 1 — done (34d1cd66b, fixes in the next commit): `combat_damage_taken` column, `TurnCount::DamageTaken`, `StaticScope::AttackingYou`, Boarded Window. Rust card + observability tests pass; Python checks for the new v11 column (archive, pinned pilot, public API, text) not yet run here (no venv in this checkout) — run them in the handoff pass.

### Slice 2 — done (2cbcf0864): `LibraryEnd::{FromTop(u8), BottomRandom}`, `PlaceTargetInLibrary`/`PlaceInLibrary` deleted and retired, `AttackBatch` amount, Screaming Swarm, Cartographer's Survey. Finding: `Decision::OrderLibrary.end` holds the state `LibraryEnd`, so the decision-group `LibraryEnd` keeps `From` and maps each placement to its nearest end (`FromTop`→top, `BottomRandom`→bottom) instead of `TryFrom`; continuation codes, decision context and action labels read that one mapping. `LookAndSelect.random_order` now places through `LibraryEnd::BottomRandom`. Passing: vow/tla/fdn/fra/observability card roots, engine lib (652). Python pinned-pilot check deferred to handoff. Note: the tla root took 422 s wall time locally; check for a slow test before CI's 5-minute per-test limit.

### Slice 3 — done (93b03d8a1): `Effect::CounterUnlessPays { cost, exile }` (exile skipped when false, so existing digests hold), `PaymentCost::with_x` binds the resolving frame's X (CR 107.3a), `PaymentProgress.exiles_countered` routes a declined counter to exile, Syncopate in `ody.rs` with reprint/booster/fixture rows. Directed tests in `cards/tests/cards/ody.rs` (decline → exile, pay → resolves, one short → decline only, X = 0 pay or decline, uncounterable stays). Heuristic `counter_tax` still reads a printed {X} as 0 (no announced X in static knowledge).

### Slice 4 — done (see the commit after 93b03d8a1): 12 VOW commons in `vow.rs` (Arm the Cathars, Piercing Light, Sanctify, Dreadlight Monstrosity, Scattered Thoughts, Serpentine Ambush, Thirst for Discovery, Bleed Dry, Courier Bat, Persistent Specimen, Honored Heirloom, Lantern of the Lost) with reprint/booster/fixture rows; one new constructor `Effect::put_in_hand_unrevealed` (Scattered Thoughts' private look). The 8 already-defined reprints are verified present with VOW rows. Directed tests in `cards/tests/cards/vow.rs`. Bramble Armor, Crushing Canopy and Mulch belong to Slice 5. No `vow.jsonl` ledger exists in the repository, so there was no ledger to update. A rebuild after a `managym-state` change takes over 10 minutes here, so run test builds in the background.

### Slice 5 — done (see the commit after 5a3540a05): 18 VOW red/green/multicolor commons in `vow.rs`, Bramble Armor (`mid.rs`), Crushing Canopy (`xln.rs`) and Mulch (`sth.rs`), with reprint/booster rows from Scryfall prints (same set-type rules as `refresh_printings.py`) and fixture rows. No new rules types. Directed tests in `cards/tests/cards/{vow,mid,xln,sth}.rs`; vow, m, s_z and catalog roots pass. Test note: `settle` returns at an empty-stack priority without flushing pending triggers, so a test that moves cards with `move_card` passes priority once first (`settle_triggers` in the vow tests).

### Slice 6 — done (679b7579f slow lands + shared `slow_land` + cross-card tests; ad8add3ea, e10f914c8 stress boards; b66bbadf0 Academy fixtures; 8f62a616a text fix + API snapshot). Findings: Syncopate's lone target is forced under `skip_trivial`, so its board stops at the X announcement (Modal, mode index = X) and the counter tax (PayOrNot), not a target choice; identical Gray Ogres group into one target offer, so `cathars-targets` gives each a distinct charge count (`distinguish` helper, shared with the older VOW boards). Slice 1 had left `manabot/semantic/text_observation.py` unimportable (interleaved damage branches) — fixed.

### Slice 7 — done: ship-review fixes (007a65afc–b4c52bc78); concept-review fixes a33fe9e26 (one `SelectionDomain::{Zone, LibraryTop}` on `Decision::SelectCards`, prefix re-read test, one owner for the mana-value bound), test fixes 13e4db6a5, 03c6b6a95.

---

## Review targets

Concept review at 84575fac0 (`scratch/concept-review.html`) confirmed all three earlier targets met (one `SelectionDomain` on `Decision::SelectCards`, the prefix re-read test, one owner for the mana-value bound) and found nothing to change in this Task. No targets remain. Only scratch files changed since the 03c6b6a95 `verify_plan` receipt; `origin/main`'s 469207c16 (Delve payment fix) touches none of these APIs. Next: deliver per the ship-review direction (auto-merge).

## Deferred findings

**Ship-review decision (2026-12-04, `scratch/ship-review-direction.md`): build F1, F2 and F5 here, drop F3 and F4, then deliver with auto-merge.** F1, F2, F5 are built (007a65afc–b4c52bc78; hidden-information fixes 0fe6b3359, b928203c5; engine lib 685, Scene + pinned pilot with no drift, Academy fixtures refreshed, `public_api check` matches).

- **N1 — File Task:** `ActionSpaceKind::LookAndSelect` (frozen integer 6) and `PromptKind::LookAndSelect` now name the generic selection kind (SelectCards, sacrifice/tap/exile/forage/behold costs). A rename (e.g. `SelectObjects`, keeping integer 6) touches Academy's prompt string, `manabot/sim/search/flat_mc.py` and ~30 card tests; the name predates this branch. Recorded in `scratch/questions.md`.
- **N2 — Drop:** `reorder_library_cards`' branch for a second library needing its owner's order has no instruction reaching it.
- `WORLDS.md:334` mentions `LookAndSelect.random_order` inside the dated MTG-239 record; it is history, left unchanged.

## Handoff verification record

*(Populated by `card-implement` and updated on fixes / `compress` with tested commit SHA and command results.)*

- 679b7579f: `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test vow --test m --test catalog` — catalog 21, m 121, vow 269 passed (7 min build). The bench_states boards (ad8add3ea) have not been compiled yet.
- 8f62a616a (all handoff checks, extension built from this commit's native sources with `maturin build --profile dev`, installed atomically as `managym/_managym.cpython-313-darwin.so`):
  - `cargo test --features benchmark --example bench_states` — 4 passed (incl. `recipes_reach_large_boards_and_real_combat_choices` over all five new boards). Note: the example requires `--features benchmark`.
  - `cargo test -p managym-cards --test vow --test m --test n_r --test s_z --test catalog --test observability` — vow 269, m 121, n_r 126, s_z 154, catalog 21, observability 98 passed; `scripts/card_tests.py` guard passed.
  - `cargo test --test conformance_tests` — 3 passed (114 s); `-p managym-cards --test catalog scryfall::` — 11 passed; `-p managym-engine --lib state_edit` — 23 passed (187 s).
  - `scripts/refresh_academy_fixtures.py` — 5 fixtures refreshed, every offer label replayed (75 s; b66bbadf0).
  - pytest: text_observation label/every_observed_field 14 passed; test_input_scales 14 passed (41 s); effect_vocabulary + admission + record_coverage + pinned_pilot 42 passed (62 s); named_observation_layout + observation_batch_archive 33 passed; public_api contract + external consumer 18 passed. `scripts/public_api.py check` passes after recording the additive `PlayerTurnHistory.combat_damage_taken`.
- 0ebc460c9, scoped from 37a647b63: `cargo check -p managym-cards` passed in 0.90 s. Both directed `boarded_window` tests passed in 75.56 s including build. The four debug `bench_states` self-tests and the `bench_layers` payment test passed in 75.21 s including build. Debug layer reads exercised the independent board and dependency assertions.
- 7b931e2d5: `uv run --no-sync python scripts/verify_plan.py run --base 37a647b63` passed in 419.872 s. The CI-profile runs passed 3 conformance, 293 rules, 2,180 card (including the earlier TLA timeout check) and 40 vector tests. The rebuilt dev extension passed 218 Python tests in 21.37 s.
- b3fb174e5, scoped from dc592f171: `uv run --no-sync python scripts/verify_plan.py run --base dc592f171` passed in 362.692 s. The verifier passed 3 conformance, 293 rules, 2,180 card and 40 vector tests. The rebuilt dev extension passed 218 Python tests in 10.06 s.
- `82b190d19` (compress) passed the final card-batch handoff. `cargo check -p managym-cards` passed in 1.96 s. A single two-job nextest build passed all 50 selected Rust tests, including 3 conformance, 11 Scryfall, 23 state-edit and 13 directed engine/card cases. The library tests cover both placement choices, the top-only payoff, and a melded pair with one surviving library arrival. The Window tests distinguish the defending player, a planeswalker and an idle creature.
- At the same commit, the atomically installed CPython 3.13 dev build passed 29 Python tests in 135.24 s. The selection covered text-observation labels and field coverage, all input scales, and the archive writer immediately before combat damage became a turn-history column. Its schema came from the earlier native writer. The archive test restores the saved prefix, verifies zero-filled combat damage and gathers the restored rows with live rows.
- Publication synced main through `8e31d35e7`. Ancestral Anger, Reclusive Taxidermist, Vilespawn Spider and the shared slow lands now use the composed `EffectValue` reads. The merged engine passed 145 directed card, Scryfall, observability and experience protocol tests and all 20 semantic conformance tests. The new semantic receipt replays 14 cases and 2,810 Commands with the base corpus's command counts and outcomes. All 50 names occur in the Scryfall fixture and the eight existing definitions have VOW booster entries.
- All five Academy opening fixtures replayed with their recorded offer labels, and 37 Academy navigation, Learn and experience tests passed. The authored match retained the acting seat and offer label of all 174 Commands. Its new live, headless and replay receipt records 175 matching checkpoints on each surface. Scene now represents Thirst for Discovery's basic-land payment and decline offers.
- The rebuilt extension matched `tests/public_api.json`. It passed 126 tests covering archive restore, named observations, input scales, the pinned pilot, effect tokens, record coverage, Scene and turn-history text. All eight authored authority and parity tests passed.
- 03c6b6a95 (Slice 7 concept-review fixes a33fe9e26 plus two test-compile fixes): `cargo test -p managym-engine --lib` selected the three directed resolution tests (LibraryTop prefix re-read, mana-value bound below zero, hidden-library inspections); they passed after an 11 min 26 s build under load ~150. `uv run --no-sync python scripts/verify_plan.py run --base bfb5ebfb4` passed in 505 s and wrote `.cache/verify-plan.json`: 3 conformance, 296 rules, 2,231 card, 58 engine and 40 vector tests, then 285 Python tests on the rebuilt dev extension. On that extension, Scene library search, card selection and the pinned pilot passed 11 tests with no drift. `scripts/public_api.py check` matched. No LibraryTop digest receipt failed, so none was regenerated.
- b4c52bc78: `verify_plan.py run --base 9d40c7ce3` ran every check green in 19 min 33 s: 3 conformance, 295 rules, 2,183 card, 58 engine and 40 vector tests, then the rebuilt dev extension passed 286 Python tests (including Scene library search). The receipt was not written because `scratch/plan.md` was edited during the run ("Verification inputs changed"); the change was scratch-only. Rerun it for a receipt if delivery requires one.

### Final compress at `2a0f2634b`

`cargo check -p managym-cards` passed. One `CARGO_BUILD_JOBS=2` nextest
build passed all 60 selected tests. The filter included the complete
`conformance_tests` binary, `scryfall::` catalog checks and `state_edit`
engine checks. Directed cases covered whole-library and prefix resampling,
a negative mana-value limit, known and random bottom placements, cascade,
Scattered Thoughts, Cartographer’s Survey, Squad Rallier, Accumulate Wisdom,
and Syncopate’s rules and heuristic tax.

The atomically installed CPython 3.13 dev build passed 36 Python tests in
34.24 seconds. These covered the text-observation label and field checks,
all input scales, all Scene library-search tests, and exact regeneration of
the checked 174-command authored match, including its two private library picks.

## Sync with the VOW cleave and Cemetery batch

The combined catalog keeps both VOW batches and their directed tests.
Witness the Future and Wandering Mind use the shared library selection
instruction. The archive reader accepts v11 rows from either side of the sync,
including archives that contain only one batch's appended columns.

The combined catalog regenerated all five Academy openings with their
recorded offers. Semantic conformance preserved the outcomes and command
counts of all 14 cases (2,810 Commands). The authored match preserved its
174 choices and winner. Its two library looks use the shared “Select” label.

## Sync with the Hobbit batch

The VOW cards use main's target clauses and share library selection and
placement with the Hobbit cards. Main's single-card bottom placement retains
the known library position.

All five Academy openings replayed their recorded Commands. The combined
semantic corpus retained 14 outcomes and 2,810 Commands. The authored match
kept its 174 choices and winner, with “Select” on the two library picks.
Live, headless and replay agreed at all 175 checkpoints. The public API
snapshot matched.

## Publication sync with the FRA Special Guests

The combined engine registers each of the 50 cards exactly once and includes
all 50 in the VOW booster index. The five Academy opening fixtures replayed
their recorded Commands. The authored match kept its 174 decisions and winner,
with agreement across live, headless and replay at all 175 checkpoints and
1,050 viewer projection checks. The 14 seeded semantic cases retained their
outcomes and command counts across 2,810 Commands. The 230 focused Python
tests covered Academy, the public API, text and policy observations, archive
restore, Scene and the pinned pilot. The `bench_states` example compiled.
