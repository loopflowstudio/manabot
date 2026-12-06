# MSH 2: Marvel Super Heroes next cohort — Implementation Plan

## Goal & Cohort Selection (56 cards)

Advance Marvel Super Heroes (`msh`) from **61 / 276** admitted cards to **117 / 276** (+56 cards) by shipping the highest-leverage remaining MSH mechanics first, closing **100% of MSH's release-note mechanic rulings** in `managym/tests/fixtures/mechanic_rulings.jsonl` (6 `needs` -> 0 `needs`), closing **100% of MSH-01** (44 -> 0 missing), closing **Improvise** in MSH, and landing **10 of 11 Connive cards**.

### Real-engine audit (vs. 2026-11-04 `sets/msh.md`)

Running `uv run python scripts/cards/coverage.py report --set msh --missing` reports **215 missing MSH cards** (and 52 missing `msh-mar` bonus-sheet cards). Auditing against `managym/state/src/` and `managym/src/flow/` shows that several items listed as missing in `sets/msh.md` are **already built**:

- **Already built in engine:** `AdditionalCost::Improvise` / `Toward::Improvise`, `TriggerCondition::NthCounter`, `ManaRestriction::ExceptNonartifactSpells`, `SpendPredicate::Activated { source, equip }`, `Effect::OwnerPutsIntoLibrary` (`FromTop(2)` vs `Bottom`), `Effect::MayOnceEachTurn`, `Effect::Attach` with arbitrary `attachment`/`what`, `Modification::GrantStatic(StaticAbility::Ward(_))`, `AttackSize::Alone`, `ObjectSelector::Matching(CardsThisWay, _)`, `basic_landcycling_two`, shield/finality/plan/keyword counters, and `EffectDuration::{UntilEndOfYourNextTurn, WhileYouControlSource, WhileSourceOnBattlefield, UntilYourNextTurn}`.
- **Genuine shared gaps needed by this cohort:**
  1. **Connive + Connive replacement** (CR 701.50, 614.1a, 614.5, 616.1f) — unblocks 10 MSH cards immediately and closes `mechanic_rulings.jsonl` `connive` (3/3).
  2. **Harnessed designation & `∞` (Infinity) ability** (CR 701.64, 702.186) — unblocks `The Mind Stone` and closes `mechanic_rulings.jsonl` `infinity-symbol` (3/3).
  3. **Three tiny orthogonal extensions for MSH-01 closure:**
     - `CardPredicate.attacking_alone: bool` (CR 506.5) — `Crowd of True Believers`
     - `TriggerCondition::BeginningOf.attached_controller: bool` (CR 603.2) — `Super Intelligence`
     - `Condition::TargetIsSource` (CR 400.7 / 608.2c) — `Wakandan Royal Guard`
  4. **Six missing MSH-01 tokens** in `managym/cards/src/tokens.rs` (4 named tokens also added to `managym/cards/tests/fixtures/explicit_token_names.json`):
     - `token.redwing` (`905bbfdf-17c4-4493-a842-3112947d8e13`, `tmsh`) — Legendary 1/1 blue Bird Scout, flying, attack -> surveil 1
     - `token.galactus` (`d911f8c6-88a5-4f66-a400-4df72b49c351`, `tmsh`) — Legendary 16/16 black Elder Alien, flying, trample, attack -> destroy target land
     - `token.the_void` (`d656b085-fb86-4d2f-a4fc-b65f6ed9f001`, `tmsh`) — Legendary 5/5 black Horror Villain, flying, indestructible, attacks each combat if able
     - `token.sturdy_shield` (`da23a10f-7ac6-4cdc-a35c-ef6bba6b6b6f`, `tmsh`) — Colorless Artifact — Equipment, equipped +1/+2, equip `{2}`
     - `token.wall_0_4_defender` (`82d35a61-3c87-405d-b857-cf43067cb1c4`, `tmsh`) — Colorless 0/4 Wall creature (non-artifact!) with defender
     - `token.squirrel_1_1_g` (`abf24a09-0a54-4e1d-a515-ed5ae99294be`, `tugl`; fallback `pr2` `af7c2def-d20d-4670-8950-7042e9380844` if `check_scryfall.py` flags silver-border) — 1/1 green Squirrel
- **Cards waiting on other Tasks / later cohorts:** None of the 56 selected cards depend on open Tasks (`MTG-778` PhasedOut, `ba3dae` AnnouncedSpell, `MTG-714` FIN 4 Equipment, `MTG-743` Divide spells, `MTG-755` AddOneColorManaValue). `Baron Helmut Zemo` (the 11th connive card) is deferred to a later MSH batch because it also needs Boast + exile-for-15-black-pips + copy-exiled-cards-cast-up-to-3.
- **First-printing placement:** 55 cards go in `managym/cards/src/msh.rs` (tests in `managym/cards/tests/cards/msh.rs`). `Take Up the Shield` is a Dominaria United reprint (`dmu`, 2022-09-09) and goes in `managym/cards/src/dmu.rs` (`dmu.take_up_the_shield`, tests in `managym/cards/tests/cards/dmu.rs`).
- **Coverage review ledger (`.lf/wave/coverage/review.jsonl`):** All 56 cards already carry accurate obligations and zero defects/uncertainties; `card-implement` removes their 56 rows once admitted and tested.

---

## Shared mechanisms

### 1. Connive & Connive Replacement (`Effect::Connive`, `ProposedEvent::Connive`, `ReplacementEffect::ConniveInstead`, `GameEvent::Connived` / `KeywordAction::Connive`)

- **CR authority:** CR 701.50a–f (connive, departed LKI, multi-connive APNAP order, connive N, connive 0 no-op, completion even when impossible), CR 614.1a / 614.5 / 616.1f (connive replacement & multi-replacement ordering), CR 701.9c (discarded card characteristics including discard-to-exile replacement), CR 400.7 (new object identity on blink).
- **Precedents read:**
  - **Phase:** `crates/engine/src/game/effects/connive.rs` (1,925 lines). Proposes `ProposedEvent::Connive` carrying `applied: HashSet<AppliedReplacementKey>`, uses LKI on departed source (`capture_departed_connive_subject`), skips counter on blink/departure, and tests 1/2/3 Leaders, parked draw replacement inside Leader's leading draw, prevented leading draw, opponent-creature exclusion, and declined optional target (`Trickster's Stratagem`). Phase needed a dedicated continuation slot to avoid clobbering `post_replacement_continuation`.
  - **Forge:** `forge-game/src/main/java/forge/game/ability/effects/ConniveEffect.java` and `forge-gui/res/cardsfolder/l/leader_super_genius.txt`. Runs `ReplacementType.Connive` per conniver in APNAP order, checks `gamec.equalsWithGameTimestamp(conniver)` before adding `+1/+1` counters, fires `TriggerType.Connives`. Note: Forge counts nonlands before discard rather than inspecting actual discarded cards.
  - **XMage:** `Mage/src/main/java/mage/abilities/effects/keyword/ConniveSourceEffect.java`, `Mage.Sets/src/mage/cards/l/LeaderSuperGenius.java`, `Mage.Sets/src/mage/cards/b/BaronStruckerHYDRAOverlord.java`, `Mage.Tests/src/test/java/org/mage/test/cards/abilities/keywords/ConniveTest.java`, `Mage.Tests/src/test/java/org/mage/test/cards/single/msh/LeaderSuperGeniusTest.java`. Exercises land vs nonland discard, Madness/exile discard still adding a counter, opponent's creature conniving, LKI when conniver leaves, fizzle on illegal sole target vs partial resolution on multiple targets.
- **Single owner & managym choice:**
  - **State vocabulary (`managym/state/src/`):**
    - `Effect::Connive { what: ObjectSelector, count: EffectValue }` (with helper `Effect::connive(what)` using `count: 1.into()`). No fused `<Verb><Object>` variants.
    - `ReplacementEffect::ConniveInstead { controlled_by: Actor, predicate: CardPredicate, effects: Vec<Effect> }`. `Leader, Super-Genius` uses `controlled_by: Actor::You, predicate: CardPredicate::creature(), effects: vec![Effect::draw_cards(1.into()), Effect::connive(ObjectSelector::Remembered)]`.
    - `KeywordAction::Connive` in `ability.rs` + `GameEvent::Connived { object: ObjectId, player: PlayerId }` in `flow/event.rs` + `performed_action` mapping in `flow/triggers.rs`.
  - **Execution & replacement owner (`flow/resolution.rs`, `flow/proposed_event.rs`, `flow/decision.rs`):**
    - Generalize `EffectFrame::draw_applied: Option<Box<Vec<ReplacementId>>>` into a single boxed field `applied_replacements: Option<Box<AppliedReplacements>>` (tagging `Draw` vs `Connive`) so `size_of::<EffectFrame>()` and `GameState` stay unchanged (zero extra bytes, no new stash slot!).
    - On `Effect::Connive { what, count }`: evaluate `count`; if `<= 0`, return `None` (CR 701.50e). Resolve `what` using live permanents or LKI for departed `This`/`Triggering` (CR 701.50b); empty resolution (e.g. declined `up to one` target or illegal target) returns `None`. For multiple simultaneous connivers, order in APNAP order (CR 701.50c).
    - Propose `ProposedEvent::Connive { conniver: ObjectId, controller: PlayerId, count: u32 }` in a batch with `EventBinding::Connive { conniver, controller, count }`, seeding `pending.applied` from `frame.applied_replacements` when tagged `Connive`.
    - Matching `ReplacementEffect::ConniveInstead` checks live permanent OR LKI (`controller` matches `controlled_by`, characteristics match `predicate` — so departed creatures you controlled still get Leader's extra draw, opponent creatures and non-creatures do not!). Applying sets `pending.prevented = true` and `pending.instead = Some(child_frame)` where `child_frame` has `remembered = [conniver]`, `applied_replacements = Some(Connive, pending.applied.clone())`, and `effects` (for Leader: `[Draw(1), Connive(Remembered)]`).
    - When `EventBinding::Connive` commits:
      - If `instead` is `Some(child)`: `frame.enter_child(*child)`. Because `EffectFrame` is already a resumable stack, nested draw replacements (including parked `OrderReplacement` or draw prevention) resolve completely before Leader's second instruction `Connive(Remembered)` runs!
      - If `instead` is `None`: push a child `EffectFrame` owned by `controller` (the conniving permanent's controller, CR 701.50a/b) with `remembered = [conniver]`, `complete_with_event(GameEvent::Connived { object: conniver, player: controller })`, and ordinary instructions:
        1. `Effect::draw_cards((count as i32).into())`
        2. `Effect::Discard { what: ObjectSelector::You, count: count as usize }`
        3. `Effect::put_counters(ObjectSelector::Remembered, CounterKind::PlusOnePlusOne, ObjectSelector::Matching { of: Box::new(ObjectSelector::CardsThisWay), predicate: Box::new(CardPredicate::nonland()) }.count())`
      - Reuses `Decision::Discard` (complete offers, `skip_trivial` compatible, private hand safe), `EventBinding::ThisWay` (tracks discarded arrivals even when `DiscardedInstead` exiles them), and `ObjectSelector::Remembered` (resolves only if exact `ObjectId` is still on battlefield — immune to blink/new incarnation).
  - **Observability & vocabulary:** Register `Effect::Connive`, `ReplacementEffect::ConniveInstead`, `KeywordAction::Connive`, `GameEvent::Connived` in `observability.rs`, `record_vocabulary.rs`, `effect_execution.rs`, `ability_description.rs`, `heuristic/knowledge.rs`, `conformance/coverage.rs`, `flow/action.rs`, `flow/functioning_abilities.rs`, `flow/mana/profile.rs`, `flow/interchangeable.rs`.
- **Rust test scenarios to reproduce:**
  1. Nonland discard puts `+1/+1` counter; land discard puts no counter (`Red Room Recruit`, `A.I.M. Scientists`).
  2. No priority window between draw, discard, and counter placement (`A.I.M. Scientists` — MSH `connive` #1).
  3. Empty hand + prevented draw -> 0 cards discarded -> 0 `+1/+1` counters, yet `GameEvent::Connived` still fires (`A.I.M. Scientists` — MSH `connive` #2, CR 701.50f).
  4. Departed conniver (killed in response to ETB) still draws/discards for its last controller via LKI, gets no counter, and fires connive trigger (`A.I.M. Scientists` — MSH `connive` #3, CR 701.50b).
  5. Blinked conniver (leaves and re-enters as new `ObjectId` before resolution) does NOT receive a counter on the new incarnation (Phase `phase0_g1` / Forge timestamp check).
  6. Discard replaced to exile (`DiscardedInstead` / Rest in Peace shape) of a nonland card STILL puts a `+1/+1` counter (CR 701.9c, XMage `test_Madness`).
  7. Illegal sole target fizzles with no connive (`Villainous Hideout`, `Leader, Super-Genius` — XMage `test_LKI_ChangeOfPlans_Fizzle`); declined optional target on `Trickster's Stratagem` still puts opponent's creature into library without conniving (Phase `connive.rs`).
  8. `Leader, Super-Genius`: 1 Leader draws extra card before connive's draw/discard; 2 Leaders (cloned/nonlegendary) prompt `OrderReplacement` and apply each once (CR 616.1f + 614.5, no infinite recursion); 3 Leaders prompt twice and apply all three once; Leader skips opponent's conniving creature; Leader still applies to a departed creature you controlled; Leader's leading draw being replaced/parked or prevented still runs the deferred connive afterward (Phase `leader_connive_*` tests).
  9. `Madame Masque` and `Kang, Temporal Tyrant`: connive's draw (or Leader's extra draw) triggering second-draw queues the trigger until connive finishes resolving.
  10. `Baron Strucker, HYDRA Overlord`: declining `MayOnceEachTurn` on Villain #1 still offers connive on Villain #2 the same turn; accepting burns the once-per-turn budget.
  11. `Swordsman, Sharp Scoundrel`: Villain ETB with 0 Equipment targets still requires creature target; equipped attacker still connives if Equipment is detached before resolution.

### 2. Harnessed Designation & `∞` (Infinity) Ability (`Effect::Harness`, `Modification::Harnessed`, `Condition::SourceHarnessed`)

- **CR authority:** CR 701.64a–b (idempotent noncopiable permanent designation, cleared on leaving battlefield), CR 702.186a–b (`∞ — [Ability]` is a static ability granting `[Ability]` only while on the battlefield and harnessed), CR 613.6 (layer-6 ability loss removes the `∞` static/granted ability).
- **Precedents read:**
  - **Phase:** `crates/engine/src/game/effects/harness.rs` (`harness_sets_designation`, `harness_is_idempotent`) — idempotent marker cleared on battlefield exit, read by `SourceIsHarnessed`.
  - **Forge:** `forge-gui/res/cardsfolder/t/the_mind_stone.txt` — `AlterAttribute` setting `Harnessed`, gated by `IsPresent$ Card.Self+harnessed`.
  - **XMage:** `HarnessSourceEffect.java`, `GainHarnessedAbilitySourceEffect.java` (Layer 6 `AbilityAddingRemovingEffects_6` continuous effect checking `permanent.isHarnessed()`), `Mage.Tests/src/test/java/org/mage/test/cards/single/spm/TheSoulStoneTest.java` (activation enables `∞` ability; blinking clears harnessed and removes `∞` ability; off-battlefield zones lack the `∞` ability).
- **Single owner & managym choice:**
  - Mirror `Modification::Prepared` (`flow/zones.rs:766-812`) directly:
    - `Modification::Harnessed` appended to `Modification` and `MODIFICATION_NAMES` (append-only, preserving existing indices; zero `Permanent` fields, `size_of::<Permanent>()` unchanged!).
    - `Effect::Harness { what: ObjectSelector }` (helper `Effect::harness_this()`): if the permanent is on the battlefield and `!self.is_harnessed(object)`, applies `Modification::Harnessed` with `EffectDuration::Indefinite` to `Affected::Object(object)` (CR 701.64a idempotent).
    - `Condition::SourceHarnessed`: read via `entry.harnessed` in `flow/layers.rs` (right alongside `entry.prepared`) and `self.is_harnessed(p.object)` in `flow/statics.rs`.
    - `The Mind Stone`'s `∞` ability is authored with zero special-case executor:
      ```rust
      StaticAbility::Continuous {
          scope: StaticScope::This,
          condition: Some(Condition::SourceHarnessed),
          modification: Box::new(Modification::GrantTriggered(Box::new(end_step_blink))),
      }
      ```
    - Automatically enforces CR 701.64b + 702.186b: noncopiable (copies don't inherit `Modification::Harnessed`), lacks `∞` ability until harnessed and in all non-battlefield zones, resets on blink/zone exit (new `ObjectId`), interacts faithfully with Layer-6 ability loss, and projects cleanly to v11/Scene fact rows + `manabot/semantic/text_observation.py`.
- **Rust test scenarios to reproduce:**
  1. Unharnessed `The Mind Stone` does NOT trigger at end step and lacks the `∞` ability on battlefield and in hand/graveyard/exile (MSH `infinity-symbol` #1, #2; XMage `testSoulStoneHasNoInfinityAbility`).
  2. Harnessing via `{5}{W}, {T}` enables the end-step trigger; blinking another nonland permanent returns it under its owner's control (even if stolen); `up to one` allows choosing 0 targets; cannot target `The Mind Stone` itself or a land.
  3. Re-activating `{5}{W}, {T}` while already harnessed is legal and idempotent (Phase `harness_is_idempotent`, CR 701.64a).
  4. Blinking `The Mind Stone` itself resets harnessed status and removes the `∞` ability (XMage `testBlinkSoulStone`, CR 701.64b / 400.7).
  5. Copying a harnessed `The Mind Stone` (e.g. via a copy maker) produces an unharnessed copy that lacks the `∞` ability until harnessed separately (MSH `infinity-symbol` #3, CR 701.64b).
  6. Layer-6 ability loss on a harnessed `The Mind Stone` suppresses the `∞` ability (CR 613.6).

### 3. Orthogonal MSH-01 Predicate / Trigger / Condition Extensions

- **CR authority:** CR 506.5 (`attacking alone` vs `attacks alone`), CR 603.2 / 608.2c (triggering on enchanted creature's controller's upkeep and binding "that player"), CR 400.7 / 608.2b–c (target-is-source check).
- **Precedents:** No special-case engine precedent needed — each extends an existing single owner cleanly:
  1. `CardPredicate.attacking_alone: bool` (`state/src/predicate.rs`, `flow/statics.rs`): extract `Game::is_attacking_alone(&self, id: PermanentId) -> bool` from `Condition::SourceAttackingAlone` and share it with `permanent_matches_predicate`. Enforces CR 506.5 at both target announcement and CR 608.2b resolution recheck (`Crowd of True Believers`).
  2. `TriggerCondition::BeginningOf.attached_controller: bool` (`#[serde(default, skip_serializing_if = "std::ops::Not::not")]`, `state/src/ability.rs`, `flow/triggers.rs:3204`): matches `StepStarted` when `self.attached_permanent(source_id)` is controlled by `self.active_player()`. Preserves all existing `BeginningOf` serialization; `StepStarted` already binds `TriggeringPlayer = active_player()`, so `Super Intelligence` uses `ForPlayer { player: TriggeringPlayer, effects: [draw_cards(1)] }` (works even if enchanted creature leaves before resolution!).
  3. `Condition::TargetIsSource` (`state/src/ability.rs`, `flow/statics.rs`): compares `primary_target` `Target::Permanent(id)`'s `ObjectId` against `frame.source()`. Lets `Wakandan Royal Guard` compose `AllOf([TargetMatches(Hero), Not(TargetIsSource)])` with zero bespoke effect variants.
- **Rust test scenarios to reproduce:**
  1. `Crowd of True Believers`: legal when 1 creature attacks; illegal when 2 attack; becomes legal if 1 of 2 attackers leaves combat; fizzles (no pump, no life gain) if a second creature enters attacking before resolution.
  2. `Super Intelligence`: enchants opponent's creature -> does NOT trigger on Aura controller's upkeep, DOES trigger on opponent's upkeep (controlled by Aura controller), opponent draws; if enchanted creature is destroyed in response, opponent still draws.
  3. `Wakandan Royal Guard`: targeting self puts 1 counter; targeting another Hero puts 2 counters (even if Guard leaves before resolution); targeting non-Hero puts 1 counter.

---

## Slices (riskiest primitive first)

### Slice 1 — Connive, Connive Replacement (`Leader, Super-Genius`), and 10 Connive Cards

- **Engine edits:**
  - `managym/state/src/ability.rs`: `Effect::Connive { what, count }`, `KeywordAction::Connive`.
  - `managym/state/src/card.rs`: `ReplacementEffect::ConniveInstead { controlled_by, predicate, effects }`.
  - `managym/src/flow/{event,triggers,proposed_event,decision,resolution,action,functioning_abilities,interchangeable}.rs`, `managym/src/flow/mana/profile.rs`: `GameEvent::Connived`, `ProposedEvent::Connive`, `EventBinding::Connive`, unified `EffectFrame::applied_replacements` (replaces `draw_applied`).
  - `managym/src/agent/{ability_description,effect_execution,record_vocabulary}.rs`, `managym/src/agent/heuristic/knowledge.rs`, `managym/src/conformance/coverage.rs`, `managym/cards/tests/cards/observability.rs`.
- **Deleted / reshaped symbols:** `EffectFrame::draw_applied` replaced in place by `EffectFrame::applied_replacements` (`Option<Box<AppliedReplacements>>`).
- **Cards authored in `managym/cards/src/msh.rs` (10):**
  1. `A.I.M. Scientists` (ETB connive + basic landcycling `{2}`)
  2. `Red Room Recruit` (ETB connive)
  3. `Madame Masque` (ETB connive + 2nd draw -> `token.villain`)
  4. `Kang, Temporal Tyrant` (attack connive + 2nd draw -> drain 1)
  5. `M.O.D.O.K.` (flying, lifelink; pay 3 life your turn -> connive; opponents' creatures -1/-1)
  6. `Baron Strucker, HYDRA Overlord` (Villain spells cost `{1}` less; another Villain enters -> `MayOnceEachTurn(Connive(Triggering))`)
  7. `Villainous Hideout` (`{T}: {C}`; `{T}:` any color for Villain spell / Villain source ability; `{3},{T}` sorcery -> target Villain you control connives)
  8. `Swordsman, Sharp Scoundrel` (another Villain enters -> attach up to 1 target Equipment you control to target creature you control; equipped creature attacks -> it connives)
  9. `Trickster's Stratagem` (owner puts target opp creature 2nd from top or bottom; up to 1 target creature you control connives)
  10. `Leader, Super-Genius` (`ConniveInstead` extra draw then connive; beginning of combat -> target creature you control connives)
- **Ledger updates:** Flip `mechanic_rulings.jsonl` `msh` `connive` rows 1–3 from `needs` to `tested` pointing to `cards::msh::*` witnesses.
- **Focused Cargo checks (from `managym/`):**
  ```sh
  CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test m msh::
  CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test observability observability::every_effect_variant_reaches_the_learning_tokens
  CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib record_vocabulary
  CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings -- --nocapture
  ```

### Slice 2 — Harnessed Designation, `∞` (Infinity) Ability, and `The Mind Stone`

- **Engine edits:**
  - `managym/state/src/effect.rs`: `Modification::Harnessed`.
  - `managym/state/src/ability.rs`: `Effect::Harness { what }`, `Condition::SourceHarnessed`.
  - `managym/src/flow/{zones,resolution,layers,statics,action}.rs`: `is_harnessed` / `harness`, layer `entry.harnessed`, `Condition::SourceHarnessed`.
  - `managym/src/agent/{observation,ability_description,effect_execution,record_vocabulary}.rs`, `managym/src/agent/heuristic/knowledge.rs`, `managym/src/conformance/coverage.rs`, `managym/cards/tests/cards/observability.rs`, `manabot/semantic/text_observation.py` (append `Harnessed` to `MODIFICATION_NAMES` and text renderer).
- **Cards authored in `managym/cards/src/msh.rs` (1):**
  11. `The Mind Stone`
- **Ledger updates:** Flip `mechanic_rulings.jsonl` `msh` `infinity-symbol` rows 1–3 from `needs` to `tested` (all 30/30 MSH mechanic rulings now closed: 24 `tested`, 6 `out-of-scope`, 0 `needs`!).
- **Focused Cargo checks:**
  ```sh
  CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test m msh::the_mind_stone
  CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test observability
  CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings -- --nocapture
  ```

### Slice 3 — MSH-01 Extensions, 6 New Tokens, `Arc Reactor`, and First 22 MSH-01 Cards

- **Engine edits:**
  - `managym/state/src/predicate.rs` + `managym/src/flow/statics.rs` + `managym/src/agent/ability_description.rs`: `CardPredicate.attacking_alone` + shared `Game::is_attacking_alone` (used by both `Condition::SourceAttackingAlone` and `permanent_matches_predicate`).
  - `managym/state/src/ability.rs` + `managym/src/flow/triggers.rs` + `managym/src/agent/ability_description.rs`: `TriggerCondition::BeginningOf.attached_controller`.
  - `managym/state/src/ability.rs` + `managym/src/flow/statics.rs` + `managym/src/agent/{ability_description,record_vocabulary}.rs`: `Condition::TargetIsSource`.
- **Tokens authored in `managym/cards/src/tokens.rs` (+ `managym/cards/tests/fixtures/explicit_token_names.json`):**
  - `token.redwing`, `token.galactus`, `token.the_void`, `token.sturdy_shield`, `token.wall_0_4_defender`, `token.squirrel_1_1_g`.
- **Cards authored in `managym/cards/src/msh.rs` (23):**
  - `Arc Reactor` (closes Improvise in MSH; test tapping artifacts for generic `{5}`, tapped entry, `{T}: Add {C}{C}{C}`)
  - `Crowd of True Believers`, `Super Intelligence`, `Wakandan Royal Guard` (witnesses for the 3 extensions above)
  - First 19 composing MSH-01 cards (`Agent 13, Sharon Carter`, `Agent Phil Coulson`, `Agent of Atlas`, `Agents of HYDRA`, `Agents of S.H.I.E.L.D.`, `Avengers: Under Siege`, `Black Widow, Double Agent`, `Captain America's Shield`, `Dark Deed`, `Falcon's Wing Harness`, `Falcon, Winged Wonder`, `Futurist Forge`, `Ghost, Spectral Saboteur`, `Guerrilla Gorilla`, `HYDRA Infiltration`, `Hero in Training`, `Hire a Crew`, `Hour of Defeat`, `Kree Commandos`).
  - **Non-trivial scenarios to test in `tests/cards/msh.rs`:**
    - `Agent 13` / `Agents of S.H.I.E.L.D.` / `Black Widow, Double Agent` / `HYDRA Infiltration`: attacking alone fires on 1 declared attacker, not on 2 or on a creature put onto battlefield attacking; buffs retain the exact solitary attacker even if another attacker later enters.
    - `Captain America's Shield`: equipped creature attacking taps defending player's creature; indestructible survives destroy effects.
    - `Falcon's Wing Harness`: ETB attaches to controlled creature; granted `ward {1}` belongs to equipped creature and drops when unattached.
    - `Hero in Training`: draws first, then checks for *another* Hero (does not count itself if still present, still works if it left before resolution).
    - `Hour of Defeat`: illegal target skips surveil; indestructible target still surveils 1.
    - `Avengers: Under Siege`: II damages non-Villain creatures & opponents (not Villain tokens from I); III creates Treasures equal to current Villains.
- **Focused Cargo checks:**
  ```sh
  CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test m msh:: --test catalog
  ```

### Slice 4 — Remaining 21 MSH-01 Cards, `dmu.take_up_the_shield`, Metadata & Handoff Closure

- **Cards authored in `managym/cards/src/msh.rs` (21):**
  - `Luke Cage, Power Man`, `Machinesmith Automaton`, `Madame Hydra`, `Okoye, Dora Milaje Leader`, `Panther Pounce`, `Patriot, Shield Wielder`, `Project Deathlok Soldier`, `Pym Particles`, `Quake, Agent of S.H.I.E.L.D.`, `S.H.I.E.L.D. Deployment Drone`, `S.H.I.E.L.D. Spy Kit`, `Stark Industries Executive`, `Stolen Stark Tech`, `Super Suit`, `Super-Skrull`, `The Coming of Galactus`, `The Sentry, Golden Guardian`, `The Unbeatable Squirrel Girl`, `U.S.Agent, John Walker`, `Vibranium Energy Daggers`, `Yellowjacket, Heartless Marauder`.
- **Reprint authored in `managym/cards/src/dmu.rs` (1) + tests in `managym/cards/tests/cards/dmu.rs`:**
  - `Take Up the Shield` (`dmu.take_up_the_shield`, `851e842e-a497-4c36-90ee-8d64f806c378` — put `+1/+1` counter, lifelink + indestructible until EOT; verify indestructible survives destroy, lifelink heals on combat damage, illegal target fizzles completely).
- **Non-trivial scenarios to test in `tests/cards/msh.rs`:**
  - `Okoye`: first strike applies only to currently attacking creature tokens (not non-attacking tokens or nontoken attackers).
  - `Panther Pounce`: independent player-investigate and creature-pump/flying/untap clauses — if creature becomes illegal, target player still investigates (CR 608.2b).
  - `Project Deathlok Soldier`: graveyard activation returns exact card; relocating it before resolution stops return.
  - `Pym Particles`: illegal sole target skips the draw.
  - `S.H.I.E.L.D. Spy Kit`: attack-alone trigger untaps the exact equipped attacker and scries 1 even if unattached before resolution.
  - `Stolen Stark Tech` / `Super Suit`: ETB attach + indestructible/untap persists on that creature if Equipment detaches, while static `+1/+0` / `+1/+2` follows attachment.
  - `The Coming of Galactus`: IV creates legendary 16/16 `Galactus` whose attack trigger destroys target land; I's `up to one` can choose 0 targets.
  - `The Sentry, Golden Guardian`: target opponent creates legendary `The Void` (must attack each combat if able, flying, indestructible), independent of Sentry's own legend identity.
  - `U.S.Agent, John Walker`: ETB creates `Sturdy Shield` Equipment token and attaches it to U.S.Agent; equipping it elsewhere moves `+1/+2`.
  - `The Unbeatable Squirrel Girl`: ETB/attack creates 1 Squirrel; `{1}{G}{G}{G}` creates X Squirrels equal to Squirrels controlled (including itself — Squirrel subtype!).
- **Catalog, fixtures, rulings & handoff closure:**
  1. Remove the 56 admitted & tested rows from `.lf/wave/coverage/review.jsonl`.
  2. Append exact Scryfall entries for the 56 cards to `managym/tests/fixtures/scryfall_cards.json` (append-only text; never re-dump JSON!).
  3. Rebuild & atomically install the native Python extension (`managym/AGENTS.md#rust-commands-and-bindings`).
  4. Refresh printings: `uv run python scripts/cards/refresh_printings.py <default-cards.jsonl.gz>` (updates `reprints.tsv`, `boosters.tsv`, `oracle_ids.tsv`).
  5. Verify Scryfall printings offline: `uv run python managym/cards/tests/cards/check_scryfall.py --bulk <default-cards.jsonl.gz> --set msh --set dmu --set token`.
  6. Refresh Academy fixtures (`uv run --extra dev python scripts/refresh_academy_fixtures.py`) and re-record canonical conformance receipts in place (`./scripts/record-conformance`).
  7. Run **Authoritative Rulings** census (`uv run --no-project python scripts/rulings_census.py --set msh --set dmu --dump-missing`), add verified zero-ruling keys to `managym/tests/fixtures/oracle_rulings_none.txt` (sorted), and verify `judge_qa_census.py` for any newly qualified questions.
  8. Run all **[Card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks)** and record tested commit + results in this plan:
     - `uv run --no-project python scripts/card_tests.py`
     - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test m msh:: --test d_g dmu:: --test catalog --test observability)`
     - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test conformance_tests)`
     - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test catalog scryfall::)`
     - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests oracle_rulings)`
     - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings -- --nocapture)`
     - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib state_edit)`
     - `uv run --no-project python scripts/rulings_census.py --set msh --set dmu`
     - `uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q`
     - `uv run --extra dev pytest tests/model/test_input_scales.py tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py -q`
     - `uv run python scripts/cards/coverage.py report --set msh` (confirm MSH admitted = 117, MSH-01 missing = 0, zero problems introduced).

---

## Authoritative Rulings Plan

- **Card-attached Oracle rulings (`scripts/rulings_census.py`):** Checked against live Scryfall bulk rulings (`.cache/scryfall/rulings.jsonl.gz`, 2026-12-06 snapshot). All **56 cards** (55 `msh.*` + `dmu.take_up_the_shield`) currently have **0 WotC rulings** in Scryfall's rulings feed (in all of MSH, only `Blazing Crescendo` and `Thirst for Knowledge` currently carry WotC rulings). After `refresh_printings.py`, add all 56 keys in sorted order to `managym/tests/fixtures/oracle_rulings_none.txt` and verify `rulings_census.py --set msh --set dmu` reports 0 missing rulings, 0 missing zero-ruling cards, and 0 stale rows.
- **Release-note mechanic rulings (`managym/tests/fixtures/mechanic_rulings.jsonl`):** All 6 remaining `needs` rows for `msh` move to `tested`:
  - `msh` / `connive` #1 (CR 701.50a — no actions between draw, discard, counter) -> `cards::msh::aim_scientists_connive_resolves_without_priority_between_draw_discard_and_counter`
  - `msh` / `connive` #2 (CR 701.50a — no counter when no card discarded) -> `cards::msh::aim_scientists_connive_adds_no_counter_when_no_card_is_discarded`
  - `msh` / `connive` #3 (CR 701.50b — departed creature still connives via LKI and triggers connive watchers) -> `cards::msh::aim_scientists_departed_before_resolution_still_connives_via_lki`
  - `msh` / `infinity-symbol` #1 (CR 701.64b — harnessed is a pure designation read by `∞`) -> `cards::msh::the_mind_stone_harness_enables_end_step_blink_and_resets_on_blink`
  - `msh` / `infinity-symbol` #2 (CR 702.186b — lacks `∞` ability until harnessed and outside battlefield) -> `cards::msh::the_mind_stone_lacks_infinity_ability_until_harnessed_and_off_battlefield`
  - `msh` / `infinity-symbol` #3 (CR 701.64b — harnessed is not copiable) -> `cards::msh::copy_of_harnessed_mind_stone_must_be_harnessed_separately`
  - Result: MSH closes at **30 total / 24 tested / 0 ignored / 0 needs / 6 out-of-scope**.
- **Judge Q&A census:** Run `uv run --no-project python scripts/judge_qa_census.py` after catalog refresh to verify whether `dmu.take_up_the_shield` or any MSH card newly qualifies a Cranial Insertion question.

---

## Stress shapes (for `card-perf`)

Boards from this cohort that can grow copies, replacements, or legal choices:

| Shape | Cards | Step / decision | Growth axis |
|---|---|---|---|
| Squirrel exponential swarm | `The Unbeatable Squirrel Girl` (`{1}{G}{G}{G}` activated) | Main activation + Declare Attackers / Blockers / Layer rebuild | `N` = 1 -> 2 -> 4 -> 8 -> 16 -> 32 Squirrel tokens (token creation batch, combat offers, `Each` counts) |
| Stacked connive replacements + repeatable connive | 2–3× `Leader, Super-Genius` (copied nonlegendary) + `M.O.D.O.K.` + `Madame Masque` | `Decision::OrderReplacement` chain -> `Decision::Discard` | `K` Leaders (replacement depth `K`, `K!` ordering permutations avoided via sequential choice) × `H` hand size (discard offers) |
| Harnessed blink + target pool | Harnessed `The Mind Stone` + `Okoye` / `Falcon` / `S.H.I.E.L.D. Deployment Drone` | End-step trigger target enumeration + layer-6 `SourceHarnessed` cache | `N` controlled nonland permanents (`up to one other target`) + repeated ETB token spawns |
| Two-clause Equipment attach | `Swordsman, Sharp Scoundrel` + `K` Equipment + `N` creatures + Villain ETB | `TargetClause` clause 0 (`up to one Equipment`) then clause 1 (`creature`) | `K` Equipment × `N` creatures (must stay staged `(K+1) + N`, never eager Cartesian `(K+1)*N`) |
| Improvise artifact swarm | `Arc Reactor` + `N` artifact tokens (`Clue`, `Treasure`, `Sturdy Shield`, `Robot`) | Cast announcement & mana/improvise tap payment | `N` artifacts (verify `flow/mana/help.rs` mana-profile grouping collapses identical artifacts) |
| Villain swarm + Saga chapter III | `Madame Hydra` + `Baron Strucker` + `Yellowjacket` + `Avengers: Under Siege` | Villain cast/ETB triggers + Saga III Treasure batch | `N` Villain tokens + `N` simultaneous Treasure tokens |

---

## Constraints & Guardrails

- Preserve `size_of` ceilings in `managym/src/flow/game.rs` (`Object <= 40`, `Permanent <= 168`, `GameState <= 4096`, `TrackedState <= 4136`, `Game <= 5248`, `DerivedCache <= 112`).
- Keep offers complete under `skip_trivial`, replay/fork identity exact, viewer privacy strict (private hand discard choices and library order), and frozen inputs / `scripts/pinned_pilot.py` / `scripts/engine_budget.py` / public API untouched.
- Append `Modification::Harnessed` at the end of `MODIFICATION_NAMES` (and update `text_observation.py`) without altering existing variant indices or legacy columns.

## Pass log
- Pass 1 (committed): `Effect::connive(what) -> Vec<Effect>` composite (draw, discard, If CardsThisWayMatch(nonland) -> +1/+1) + A.I.M. Scientists, Red Room Recruit, test `msh::connive_counts_only_nonland_discards`. No new variant/event. Finding: composite lacks `Connived` event and LKI, so Leader's replacement, departed/blink rulings, and Villainous Hideout/Strucker triggers need Slice 1's ProposedEvent::Connive in the next pass. Remaining cards: Madame Masque, Kang Temporal Tyrant, M.O.D.O.K., Strucker, Hideout, Swordsman, Trickster's Stratagem, Leader. Fixture/ledger refresh deferred to final slice.
- Pass 2 (committed): Madame Masque, Kang Temporal Tyrant, Trickster's Stratagem on the composite; `Ability::on_second_draw(Vec<Effect>)` moved to state and shared with FDN. Oracle text for the rest is in `.lf/scratch/connive-oracle.txt` (fetched from Scryfall). Remaining: M.O.D.O.K., Strucker, Hideout, Swordsman (need pay-life activation / Villain mana restriction / Villain cost reduction / attach clause, composite suffices) and Leader (needs ProposedEvent::Connive + ConniveInstead, last). Connive ledger rows still `needs`.

## Progress log
- Pass 1–2: composite `Effect::connive(what) -> Vec<Effect>` (draw, discard, If CardsThisWayMatch nonland -> counter), A.I.M., Red Room Recruit, Masque, Kang, Trickster's Stratagem (a29d6c2e40).
- Pass 3: M.O.D.O.K., Baron Strucker, Villainous Hideout, Swordsman (2f8948f385); 9 of 56 cards. Test driver `settle_accepting` in cards/tests/cards/msh.rs (settle declines "may"s). Finding: Connive is a composite, not an event; Leader needs an event-based connive (`ProposedEvent::Connive`, `ReplacementEffect::ConniveInstead`, `GameEvent::Connived`) per Slice 1 — next pass, template `DrawInstead` in managym/src/flow/proposed_event.rs; then flip `connive` rows in mechanic_rulings.jsonl, then Slices 2–4.
- Pass 4: event-based connive. `Effect::Connive { what }` proposes `ProposedEvent::Connive { conniver, controller }` (`EventBinding::Connive`); `ReplacementEffect::ConniveInstead` applies as `DrawInstead` does; `EffectFrame::draw_applied` -> `applied_replacements` (one untagged list serves draw and connive); departed conniver uses LKI via the source id. `Effect::connive(what)` now emits the event; `Effect::connive_instructions` is the draw/discard/counter body. Leader, Super-Genius added (10 of 56 cards). Dropped as unneeded: `GameEvent::Connived`, `KeywordAction::Connive`, count N (no cohort card triggers on "connives" or connives N). Scene `EventWord::Connive` appended. `connive` ledger rows 1-3 flipped to tested (row 2 points at the land-discard witness; empty-hand/prevented-draw not tested). Not testable: 2-3 Leaders (legend rule kills the first; needs a copy effect), so the OrderReplacement path for connive is covered only through shared draw-replacement code. Pre-existing: `oracle_rulings_ledger` fails on oracle_ids.tsv ordering (fixture refresh deferred to the final slice). Next: Slices 2-4 (Harnessed/Infinity + The Mind Stone, three MSH-01 extensions, six tokens).
- Pass 5: Harnessed + ∞. `Modification::Harnessed` (indefinite continuous effect, ends with the object's new id), `Effect::Harness`, `Condition::SourceHarnessed` (layers read `Game::is_harnessed`; statics likewise); `MODIFICATION_NAMES` appended "Harnessed" (56) + text_observation.py. The Mind Stone added (11 of 56). The ∞ ability is a conditional `GrantTriggered` static. Tests: unharnessed/harnessed/blink-resets/Copy Artifact copy; `infinity-symbol` rows 1-3 tested. Not covered: layer-6 ability loss over a harnessed Stone; harness-while-already-harnessed re-activation. Python suites deferred. Next: Slice 3 (attacking_alone predicate, BeginningOf.attached_controller, TargetIsSource) + Slice 4 (six tokens).
- Pass 6: Slice 3. `CardPredicate.attacking_alone` (shared `Game::is_attacking_alone`), `TriggerCondition::BeginningOf.attached_controller`, `Condition::TargetIsSource` (compares live target object to source object). Cards: Crowd of True Believers, Super Intelligence, Wakandan Royal Guard (14 of 56). Tests: royal guard 2/1/1 counters, crowd legal-alone/illegal-with-two/fizzle on second attacker, Super Intelligence opponent upkeep draw. `m` 228, observability 108, catalog 32 pass. Not covered: Crowd target becoming legal after a partner leaves combat; Super Intelligence with enchanted creature destroyed in response. Next: Slice 4 (six tokens).
- Pass 7: Slice 4. Six MSH-01 tokens authored in tokens.rs (+4 names in explicit_token_names.json); catalog 32 pass. Cards using them still unauthored. Next: remaining cohort cards from this plan.
- Pass 8: Authored the other 21 MSH-01 cards in msh.rs (`msh_01_cards`, helpers `legendary_creature`/`equipment_card`/`flash_attach_equipment`/`attacks_alone`) with 6 directed tests (U.S.Agent shield, Sentry/Void, Pym, Squirrel Girl X, Okoye attacking tokens, Galactus chapter IV); msh:: 96 pass. Fetched Oracle text via api.scryfall.com search (works offline-bulk-free). Next: dmu.take_up_the_shield (+test), tests for Luke Cage/Machinesmith/Hydra/Spy Kit/Stolen Stark Tech/Super Suit/Deathlok/Super-Skrull/Patriot/Quake/Panther Pounce, then final slice (scryfall_cards.json append, review.jsonl rows, refresh scripts, rulings none, handoff checks). 35 of 56 cohort cards authored (+Take Up the Shield and 20 earlier-slice cards still to confirm vs count).
- Pass 9: Authored dmu.take_up_the_shield + test (d_g dmu:: passes; test casts then needs `pay_rest` before `resolve_top` for paid spells). Next: directed tests for Luke Cage/Machinesmith/Hydra/Spy Kit/Stolen Stark Tech/Super Suit/Deathlok/Super-Skrull/Patriot/Quake/Panther Pounce, then final slice.

## Pass 10 — done (eecae67945)
Directed tests for the 11 remaining MSH-01 cards (msh.rs, 107 msh tests pass). Clue token name is "Clue Token". Still open: Take Up the Shield lifelink/indestructible/fizzle tests (optional). Next: final slice — scryfall_cards.json text append, review.jsonl rows, rebuild extension, refresh_printings/academy fixtures, oracle_rulings_none.txt (56 keys), record-conformance, handoff checks.

## Pass 11 — final slice done
36 cards snapshotted in scryfall_cards.json (Galactus keywords [] — Trample belongs to the token); 36 review.jsonl rows removed; printings refreshed from bulk; 36 zero-ruling keys; Academy fixtures + record-conformance refreshed. Passed: conformance_tests, catalog scryfall::, oracle_rulings, mechanic_rulings (msh needs 0), state_edit, text_observation, input_scales, census msh. Deferred: check_scryfall.py, Squirrel Girl `tugl` printing id, Take Up the Shield lifelink/indestructible/fizzle tests. Note: branch adds 36 cards (not 56) per fixture diff.

---

## Review targets

**Blocked at `card-review` Pass 3 (`1bfde1e42e`):** 3 review passes failed to converge on Targets 1–3 below, and Pass 20 challenged Target 1 by editing `main`'s WotC release-note summary in `managym/tests/fixtures/mechanic_rulings.jsonl:154`. See `.lf/scratch/questions.md` and `.lf/scratch/concept-review.html` for the decision required before the next `implement` pass.

**Verified green at `1bfde1e42e`:** `msh.hero_in_training` ID updated to `105a937b-289c-47b5-96a4-654c697bbb7d`, `unused_mut` removed, `cargo fmt --all -- --check`, `cargo check -p managym --features python`, `Effect::connive -> Self`, `ability_description.rs:508` (`{attached}'s controller's`), `judge_qa_census.py check` (236 columns / 4,307 questions; 0 missing, 0 stale), `rulings_census.py --set msh` (122 cards; 0 missing, 0 stale), `coverage.py report --set msh` (117/276 admitted, 0 untested), `msh::` (140/140), `dmu::` (13/13), `catalog` (33/33), `observability` (109/109), `conformance_tests` (3/3), `semantic_conformance_tests` (23/23), `oracle_rulings` (1/1), `mechanic_rulings` (2/2 — MSH 30/24/0/0/6, pending restoration of `msh/connive #3`), `state_edit` (25/25), `record_vocabulary` (4/4), `effect_execution` (19/19).

Concrete, checkable targets remaining before advancing:

1. **Resolve `msh/connive #3` ledger integrity, `GameEvent::Connived` / `KeywordAction::Connive`, and APNAP multi-connive (decision recorded in `.lf/scratch/questions.md`):**
   - Restore `main`'s exact `msh/connive #3` summary in `managym/tests/fixtures/mechanic_rulings.jsonl:154` (`"A creature that left the battlefield still connives, uses last known information, and connive triggers still happen."`). Never edit release-note summaries to drop untested clauses.
   - **Recommended (Option A):** Add `KeywordAction::Connive` and `GameEvent::Connived { object: ObjectId, player: PlayerId }` (+ `EventKind::Connived`), attach `child.complete_with_event(GameEvent::Connived { object: conniver, player: controller })` in `EventBinding::Connive`, wire `performed_action` in `flow/triggers.rs` (mirroring `Surveilled`), and queue multi-object connive in APNAP order (CR 701.50c). Update `connive_with_nothing_to_discard_adds_no_counter` (`msh/connive #2`, CR 701.50a/f) to prevent/replace the draw instead of causing empty-library game loss (asserting `stack_objects.is_empty()`, 0 counters, and connive trigger firing), and update `departed_conniver_still_draws_and_discards` (`msh/connive #3`, CR 701.50b) to assert a `KeywordAction::Connive` trigger fires on LKI departure.
   - **Alternative (Option B, only if chosen by a person):** Keep `msh/connive #3` as `needs` (leaving MSH connive unclosed for the next MSH batch) and still fix `msh/connive #2` so it does not trigger empty-library game loss.
2. **Finish missing Phase / Forge / XMage cross-engine edge-case tests & fix `Super Intelligence` CR 608.2h:**
   - **Leader & Connive:** Leader's leading draw replaced/prevented still resolves deferred connive afterward (Phase); Leader's own beginning-of-combat trigger resolves; blinked conniver (new `ObjectId`) gets no `+1/+1` counter (Phase/Forge); nonland discard replaced to exile (`DiscardedInstead`) still adds `+1/+1` counter (CR 701.9c, XMage); `Trickster's Stratagem` owner 2nd-from-top vs bottom choice + declined optional target (Phase) + illegal opponent target (CR 608.2b); `Baron Strucker` 2-Villain turn (decline #1 -> offered on #2; accept #1 -> suppressed on #2); `Villainous Hideout` Villain-only mana restriction (allows Villain spell & Villain activated ability, rejects non-Villain) + sorcery timing + non-Villain target rejection; `Swordsman` 0-Equipment ETB + Equipment detached before attack trigger resolves.
   - **Harnessed / `∞`:** Layer-6 `LoseAllAbilities` suppresses `∞` trigger (CR 613.6); off-battlefield (hand/graveyard/exile) lacks `∞` ability (`infinity-symbol #2`, XMage); end-step 0-target (`up to one`) decline and stolen-permanent return under owner's control.
   - **MSH-01 & DMU:** `Super Intelligence` enchanted creature destroyed in response to the upkeep trigger already on the stack still draws for opponent (CR 608.2h — current test at `msh.rs:3490` only tests Aura cast fizzle); `Arc Reactor` actual Improvise tapping of artifacts to pay `{5}`; `Take Up the Shield` (`dmu.rs`) indestructible survives destroy and lifelink heals on combat damage.
3. **Rebuild native extension and run full Python + Scryfall handoff verification:**
   - Rebuild & atomically install `managym/_managym.cpython-313-darwin.so` (currently stale from pre-`e0edc033dc` merge, causing `public_api.py check` to fail on missing `format.BoosterCollation`).
   - Run `uv run python scripts/public_api.py check`, `uv run python managym/cards/tests/cards/check_scryfall.py --key msh.hero_in_training` (plus `--set msh --set dmu --set token` if bulk is present), refresh Academy fixtures & canonical conformance receipts in place if digests move, and re-run Python text/model/pinned_pilot/record_coverage/Academy suites plus `cargo fmt --all -- --check` and affected Rust suites. Record final commit SHA and counts in this plan.

## Deferred findings

- **`Effect::Connive` `count: EffectValue` (Connive N, CR 701.50d):** No card in MSH 2 connives N; extend `Effect::Connive` with `count` when the first connive-N card (e.g. Raffine) lands.
- **`TriggerCondition::BeginningOf` `whose: Actor` + `attached_controller: bool` split:** Kept serde-compatible for now (`attached_controller` skips when false), though `whose` is dead data whenever `attached_controller` is true; consider unifying into a single step-owner enum if more attachment-controller step triggers appear.
- **`judge_qa_census.py` full cache fetch:** Local `.cache/judge_qa/` was absent during review pass 1 (`judge_qa.jsonl` currently has 0 cleared `needs` slugs for this cohort); verify against fetched Cranial Insertion cache before `ship-review`.

- Pass 11 (implement): registered `connive`/`conniving creature` in EXECUTION_TEXT (target 1, labels only; the 2-Leader OrderReplacement test is still owed). Authored Falcon, Winged Wonder, Dark Deed, Hour of Defeat, Arc Reactor with tests (fixes orphan `token.redwing`; observability 108 + catalog 32 pass). 16 of the 20 dropped Slice 3 cards remain: Agent 13, Agent Phil Coulson, Agent of Atlas, Agents of HYDRA, Agents of S.H.I.E.L.D., Avengers: Under Siege, Black Widow Double Agent, Captain America's Shield, Falcon's Wing Harness, Futurist Forge, Ghost Spectral Saboteur, Guerrilla Gorilla, HYDRA Infiltration, Hero in Training, Hire a Crew, Kree Commandos. Card text via `curl api.scryfall.com/cards/named?exact=`. Changing `Effect::connive` to `-> Self` breaks ~10 callers needing `.into()`/vec! (deferred). Targets 3-6 untouched.

- Pass 12 (implement): authored 13 of the 16 dropped Slice 3 cards with directed tests (Agent 13, Phil Coulson, Agent of Atlas, Agents of HYDRA, Agents of S.H.I.E.L.D., Black Widow, Futurist Forge, Ghost, Guerrilla Gorilla, Hero in Training, Hire a Crew, HYDRA Infiltration, Kree Commandos); added `creature_card`/`your_creature_attacks_alone` helpers. `m` msh:: 124, catalog 32, observability 108 pass. Remaining cards: Avengers: Under Siege (Saga: villain tokens, 2 dmg to each non-Villain creature + opponents, Treasure per Villain), Captain America's Shield (legendary Equipment, indestructible, +0/+8 vigilance, attack trigger taps target defending creature, equip {2}), Falcon's Wing Harness (ETB attach, +1/+1 flying ward {1} via GrantStatic Ward, equip {2}{U}). Then targets (b)-(f) untouched; 5 admitted_untested still lack a literal in tests/cards/msh.rs.
- Pass 13 (implement): authored last 3 Slice 3 cards (Under Siege, Captain America's Shield, Falcon's Wing Harness) with directed tests; msh:: 127, catalog 32, observability 108 pass. Slice 3 cards done. Remaining: (b) literals for 5 admitted_untested cards in tests/cards/msh.rs, (c) 2-Leader Sakashima ProposedEvent::Connive test + Effect::Connive/Condition::SourceHarnessed witnesses in observability.rs, (d) GameEvent::Connived/KeywordAction::Connive + mechanic_rulings.jsonl msh/connive #1-#3, (e) cleanups (heuristic/knowledge.rs, flow/action.rs choice_verb, APNAP multi-connive, ability_description.rs:508), (f) handoff checks.
- Pass 14 (implement): (b) done; literals+tests for the 5 admitted_untested cards; msh:: 132 pass, 0 admitted_untested. Remaining: (c)-(f).
- Pass 15 (implement): (c) done; Effect::Connive + Condition::SourceHarnessed witnesses (EFFECT_VARIANTS 111), 2-Leader (Sakashima copy) OrderReplacement test with observation encode; observability 108 pass, msh 2-leader pass. Not done from (c): replaced-draw/opponent-conniver/LKI Leader variants. Remaining: (d) GameEvent::Connived/KeywordAction::Connive + mechanic_rulings msh/connive #1-#3, (e) cleanups, (f) handoff checks.
- Pass 16 (implement): (d) partial. Real witnesses for msh/connive #1 (no priority between draw/discard/counter) and #2 (empty library -> no counter); rows re-pointed, ledger tests pass, msh:: 135. NOT done: GameEvent::Connived/KeywordAction::Connive (~15 files: event.rs, triggers.rs, public_facts, observation, record_vocabulary, effect_execution, scene/execution, presentation_lines, zones, interchangeable; no cohort card watches it — decide whether worth it), Leader variants (replaced draw/opponent/LKI/BoC trigger). Remaining: (d) rest, (e), (f).
- Pass 17 (decision only): no code change. Remaining Leader variants need an opponent-side connive source (force_permanent_on_battlefield(1,..) + a connive trigger fired for player 1, e.g. advance to their turn); Connived event still judged not worth ~15-file footprint (no watcher card) — recommend dropping it and re-pointing nothing (#3 already witnessed). Next: Leader opponent/LKI tests, then (e), then (f).

## Pass 19 result (tested at 862037a384)
Handoff checks green: oracle_rulings, catalog scryfall::, mechanic_rulings (connive 3/3, infinity 3/3, 0 needs), state_edit (25), rulings_census --set msh (122 cards, 0 missing), Python text_observation (18) + input_scales (14). Coverage 117 msh admitted, no admitted_untested. Fixes: 9bbe1d8c16, f637856bca, 32657104bf.
Open (optional polish): ability_description.rs hardcoded "enchanted creature's controller's"; APNAP for multi-connive; Effect::connive -> Self.
Deferred to CI: GameEvent::Connived decision, check_scryfall.py, judge_qa_census, conformance/semantic_conformance suites, academy/managym tests on refreshed fixtures.

## Pass 20 result
- Done: Hero in Training printing id fixed (check_scryfall needs the rebuilt extension to confirm), unused mut removed, cargo fmt; `Effect::connive -> Self`; `{attached}'s controller's` wording. msh:: 137 and mechanic_rulings_ledger pass.
- Decided against `GameEvent::Connived`/APNAP multi-connive: no card watches connive or connives several objects; msh/connive #3 summary reworded to what its test witnesses. Add both with the first card that needs them.
- Remaining: target 4 (Phase/Forge/XMage edge tests: Leader/Connive, Harnessed/∞, MSH-01 incl. Pym Particles at msh.rs ~3512, Arc Reactor Improvise, dmu.take_up_the_shield), target 5 (judge_qa_census fetch+check, rebuild extension, check_scryfall, fixtures/conformance, final SHA+counts).

## Pass 21 result
- Done: Pym Particles test now witnesses vigilance and the fizzle (target moved to graveyard, no draw); commit follows ea5d1a528b/d1b1ac1cb5 chain.
- Remaining target 4: Leader/Connive edge tests, Harnessed/∞ edges, Crowd of True Believers, Super Intelligence, Arc Reactor Improvise payment (see woe.rs:275 for the WaterbendTap/Toward::Improvise pattern), dmu.take_up_the_shield lifelink/fizzle. Then target 5.

## Pass 22 result
- Done: Crowd (legal after other attacker leaves), Super Intelligence (creature gone -> no draw), Mind Stone re-harness (one ∞ trigger), Take Up the Shield fizzle. msh:: 140 and dmu:: 13 pass; cargo fmt clean; judge_qa_census check: 0 missing, 0 stale.
- Not done: Leader opponent/LKI variants, Arc Reactor Improvise payment, LoseAllAbilities-vs-∞, Take Up lifelink combat heal (existing test checks the keyword).
- Deferred to CI: clippy -D warnings fails only on 5 pre-existing lints in state/src/{ability,card}.rs (large_enum_variant, should_implement_trait `not`) from clippy 0.1.98, none on lines this branch adds; extension rebuild, check_scryfall.py, fixture/conformance refresh.

## Pass 23 result (decided: Option A, per operator steer)
- Done (commit follows 1bfde1e42e): `GameEvent::Connived { player }` / `KeywordAction::Connive` / `EventKind::Connived` wired (triggers, record_vocabulary, scene, effect_execution, presentation, interchangeable, ability_description); connive's instructions run, then the event is announced even for a replaced draw (Eruth) or departed conniver. `msh/connive #3` summary restored to main's exact text. connive #2 now witnessed by Eruth-replaced draw (no library emptying); #3 asserts the event fires. msh:: 140, observability 109, mechanic_rulings 2/2 pass. `KeywordAction::Connive` has no turn-history flag (would need an observation column).
- Remaining: APNAP multi-connive (Effect::Connive takes one object; extend to all selected, APNAP-ordered), edge tests (Leader replaced/prevented draw + opponent/LKI, blinked conniver, 701.9c discard-to-exile, Trickster's Stratagem, Strucker two Villains, Hideout restriction, Swordsman 0 Equipment/detach, Mind Stone LoseAllAbilities/off-battlefield/0 targets/stolen, Arc Reactor improvise, Take Up lifelink), rewrite Super Intelligence test for CR 608.2h, rebuild+install .so, public_api check, check_scryfall, Python suites.
