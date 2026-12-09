# DFT 3 — Aetherdrift Third Cohort Plan (64 Standard Cards)

**Task:** `11760c` — Advance Aetherdrift (`dft`) Standard coverage from **143/271 (52.8%)** to **207/271 (76.4%)**, closing Batch D (2 remaining), Batch B (30 remaining), and Batch C (29 remaining), plus 3 pure-composing Batch E cards (`Broadside Barrage`, `Broodheart Engine`, `Wretched Doll`).

**Remaining for DFT 4 (out of scope here):** 64 Standard cards (Batch E remaining 26, Batch G 3, Batch H 13, Batch I 16, Batch J 4, Batch K 2) + 10 Special Guests (`dft-spg.tsv`) + Limited collation closure (`scripts/cards/refresh_collation.py --set dft`, `coverage.py report --set dft --close dft`, `validate_collation.py --table --set dft`, `CLOSED_LIMITED_SETS` / `CLOSED_COLLATIONS`).

---

## Review targets

Review pass 1 (reviewed at `d430c33c49`; see `.lf/scratch/concept-review.html`). All items below block `advance` and must be resolved in the next implementation pass(es):

1. **M1 (`Molt Tender`) compile fix, planner soundness, & CR 605.3b cost-payment ordering:**
   - Fix `managym/src/flow/mana/tests.rs:2810` (`missing field graveyard_exile`) so `cargo nextest run -p managym-engine --lib` compiles and `state_edit`, `record_vocabulary`, `effect_execution`, and `mana::tests` all pass.
   - Add `graveyard_exile == 0` guards to `managym/src/flow/mana/matcher.rs` (`fixed_fee_tap` line 194 and `counted_unit_cost` line 217), add `x.graveyard_exile != y.graveyard_exile` to source equivalence (`managym/src/flow/mana.rs:488-500`), and include `budget.graveyard >= ability.graveyard_exile` in `source_bounds` (`mana.rs:2315`).
   - Replace the blanket `if model.coupled.is_some() || help.delve.is_some() { model.life.graveyard = 0; }` (`mana.rs:4007`) and the unreserved `PaymentCost::ExileFromGraveyard` shortfall bug (`payment.rs:1770`) with exact graveyard-count accounting: a spell/ability's own `ExileFromGraveyard` or Delve cost reserves from the shared graveyard pool without either hiding legal `Molt Tender` activations when enough cards exist or allowing double-spending the last graveyard card; handle `Obligation::Exile` accurately in coupled search.
   - Pay the graveyard exile cost *before* emitting `AbilityActivated` (CR 605.3b, currently emitted early at `mana.rs:7108`) through cost-payment UI (`PayCost` / `CostComponent::ExileFromGraveyard`) instead of `Effect::select_cards` (`LookAndSelect` at `mana.rs:7150`).
   - Add directed Rust tests that *cast spells* using `Molt Tender`: (a) `{G}` spell uncastable with empty graveyard + ready `Molt Tender`, (b) `{2}` spell uncastable with 2 `Molt Tender`s + 1 graveyard card (and castable with 2 cards), (c) `Molt Tender` + `Birds of Paradise` on the same board are not collapsed by sibling pruning, (d) `Molt Tender` + Delve / `ExileFromGraveyard` spell shares graveyard budget accurately without blackout or double-spend.
2. **M2 (`Pit Automaton`) departed stack-ability copy LKI (CR 707.10b) & missing scenario witnesses:**
   - Extend departed-object copy LKI (`managym/src/flow/retarget.rs:410-445` and trigger capture) so `Effect::CopyTriggeringObject` still copies a `Target::StackAbility` that was countered/removed before `Pit Automaton`'s delayed trigger resolves.
   - Add directed tests for: (a) countering the original exhaust ability in response still produces the copy via LKI and consumes the delayed trigger once, (b) `{C}{C}` pays activated abilities (including exhaust/crew/cycling) and refuses spell casts and ward payments, (c) copying a targeted/X exhaust ability preserves X (`Mindspring Merfolk` X=2) and allows choosing a new target (`Loot`'s Bolt) without re-triggering activation triggers.
3. **Batch C authored-card rules fixes:**
   - `Sabotage Strategist` (`managym/cards/src/dft.rs:982`): change `attacked_kind: AttackedKind::PlayerOrPlaneswalker` to `AttackedKind::Player` (CR 508.3a/d) and add a witness proving attacks against a planeswalker you control do not trigger it.
   - `Mindspring Merfolk` (`managym/cards/src/dft.rs:513`): constrain `CardPredicate::subtype("Merfolk")` with `CardType::Creature` so noncreature Merfolk permanents are not given counters.
   - `Adrenaline Jockey` (`managym/cards/src/dft.rs:888-913`): implement `Condition::PlayerTurn(PlayerSelector)` (and project it across `ability_description`, `record_vocabulary`, `observability`, `ContextRead`) and replace the two duplicated triggers with one canonical `"Whenever a player casts a spell, if it's not their turn..."` trigger.
   - `Riverchurn Monument` (`managym/cards/src/dft.rs:933-968`): replace sequential `Effect::ForEachTarget` with simultaneous per-player `Effect::MillCards` (`per_player: bool` or per-target count evaluation in one `EventBatch`, CR 608.2c / 701.13a) and add witnesses for targeting both players simultaneously (reading each player's pre-mill graveyard count) and targeting 0 players (still exhausting).
4. **Complete remaining 19 planned DFT 3 cards (Slices 2, 3, 4, 6a) + Slice 7 stress states & handoff checks:**
   - **Slice 2 (M3, 1 card):** `NameFilter::{Any, ArtifactOnly, Nonland}` unification, `EntryChoiceKind::NonlandCardName`, cross-zone + fixed-mana-ability `CostChange::Increase` (applied before reductions per CR 601.2f), and `Skyseer's Chariot` with all 4 planned tests.
   - **Slice 3 (M5, 2 cards):** `SacrificeCost.one_or_more`, `objects(Paid(how))` fast path, `AddOneColorManaValue` frame `chosen_value`, `PaymentCost::ExileFromGraveyardX`, and `Radiant Lotus` + `Winter, Cursed Rider` with their planned tests (including Winter's Oracle rulings `83b6d0db4543` and `6e6281d45489`).
   - **Slice 4 (M4, 1 card):** `How::Exerted`, `EffectDuration::YourNextUntapStep` (duration code 11 across `shared_effects.rs`, `text_observation.py`, `academy/ui/src/lib/board/inspect.ts`), and `Basri, Tomorrow's Champion` with all 4 planned tests (including double-exert CR 701.39b and stolen-creature XMage #3183 CR 701.39a).
   - **Slice 6a (M6 + 15 Batch B cards):** `EffectValue::PermanentsEnteredThisTurn`, `TurnState.attacks_this_combat` + `Condition::AttackedThisCombat`, 10 Saddle Mounts (`Brightfield Glider`, `Brightfield Mustang`, `Bulwark Ox`, `Dracosaur Auxiliary`, `Gilded Ghoda`, `Gloryheath Lynx`, `Guardian Sunmare`, `Lagorin, Soul of Alacria`, `Unswerving Sloth`, `Venomsac Lagac`), and 5 Pilot/history cards (`Back on Track`, `Cloudspire Coordinator`, `Defend the Rider`, `Dynamite Diver`, `Fearless Swashbuckler`), advancing `dft` coverage to `207/271 (76.4%)`.
   - **Slice 7:** Add `managym/examples/bench_states/dft_third.rs` (registered in `cohorts.rs`), rebuild native extension (`scripts/build_managym_extension.py`), refresh Scryfall/printings/Oracle rulings for all 64 cards, and record clean results + commit SHA for every card-batch handoff check in `plan.md`.
5. **Missing Forge/XMage edge-case witnesses on already-authored Batch B/C cards:**
   - `Sita Varma, Masked Racer`: decline optional base-P/T change, negative power (CR 107.1b), LKI power if Sita dies in response, and later buffs not changing snapshotted base P/T.
   - `Gastal Blockbuster`: no target chosen before sacrificing, opponent response window on reflexive trigger (`8d622c8aec6c`), and declining sacrifice.
   - `Agonasaur Rex` / `Howler's Heavy`: cycling trigger resolves before draw, countering cycling vs trigger independently (`07128e3a98c4`, `09c89ed84d6c`, `d94f31510b2c`).
   - `Cryptcaller Chariot` / `Scrounging Skyray`: batch discard of 2+ cards creates that many tapped Zombies / +1/+1 counters in one trigger.
   - `Roadside Assistance`: Aura stays attached when Vehicle stops being a creature at cleanup; Pilot token's actual power remains 1 (`90bacaa912e8`).
   - `Broodheart Engine`: upkeep surveil 1 trigger.

## Deferred findings

- **Separate bug Task (`msh` Teamwork):** `tests/model/test_record_coverage.py[76]` (game 77, zero DFT cards) fails with `_managym.PyAgentError: empty non-terminal action space: LookAndSelect` on `Repulsor Blast` after `ChooseTarget`. Track as a separate `msh` bug Task and re-verify `test_record_coverage.py` once the remaining 19 DFT cards are admitted.
- **Cleanup notes (low priority):** Rename `SearchState.life` / `PaymentModel.life` / `CachedPayment.life` / `Game::life_budget` to `budget` / `cost_budget` alongside `CostBudget`; add `nonmana_only: true` witness coverage in `observability.rs` and `ability_description.rs` unit tests; consider including `self.mana_graveyard_exile().is_some()` in `ActivatedAbilityDefinition::mana_parts` `finite` check for future non-tapping graveyard-exile mana abilities; pre-existing `dft.caradora_heart_of_alacria` ruling `21894eb501f6` (`needs: ["opposing-counter-replacements"]`) stays out of DFT 3 scope.

---

## 1. Engine Audit Against Real Types

Audited all 64 cards against `managym/state/src/` and `managym/src/flow/` (not ledger tags). All 64 cards have `dft` as their first printing (zero reprints in this cohort) and live in `managym/cards/src/dft.rs` (Cargo test root `--test d_g`, filter `dft::`). All required tokens already exist in `managym/cards/src/tokens.rs`: `token.pilot_1_1_c_crew_saddle`, `token.thopter_1_1_c_flying`, `token.zombie_2_2_b`, `token.treasure`, `token.cat_1_1_w_lifelink`. All 64 Oracle IDs already carry accurate cohort/dependency/obligation rows in `.lf/wave/coverage/review.jsonl` (left untouched per `managym/cards/tests/cards/README.md#coverage-records-and-refresh`).

- **Pre-existing build blocker on `HEAD` (`8580b5079c`):** `managym/state/src/effect.rs:882` (`EffectDuration::reads_source`) is missing the `Self::EndOfCombat => false` arm after merging DFT 2 (`8580b5079c`) with `e03ee8cfdd`. Fixed in Slice 0.
- **Already implemented in DFT 1/2 (do not re-build):** Incremental crew/saddle contributor selection (`CostComponent::TapPower`, zero/excess contributors, `CombatRule::CrewSaddlePowerBonus`, `CombatRule::CrewSaddleWithToughness`, `TriggerCondition::CrewsOrSaddles`), Rover Blades detachment, Exhaust per-ability tracking (`ActivationRestrictions.exhaust`, `TriggerCondition::ActivatesAbility { exhaust_only }`), Cycling X + discard/cycling trigger ordering (`TriggerCondition::YouCycleThis`, `Per::Batch` discard with `TriggeringAmount`), batched attack `Remembered` bindings (`TriggerMember::AttackBatch`), reflexive `Effect::WhenYouDo`, `"with counters on them"` (`none_of: [no_counters: true]`), and `SpendPredicate::Activated { source: default }`.
- **Cards composing today (54 / 64):**
  - **Batch B (28/30):** `Air Response Unit`, `Apocalypse Runner`, `Back on Track`, `Boosted Sloop`, `Brightfield Glider`, `Brightfield Mustang`, `Broadcast Rambler`, `Bulwark Ox`, `Burner Rocket`, `Clamorous Ironclad`, `Debris Beetle`, `Defend the Rider`, `Dracosaur Auxiliary`, `Dynamite Diver`, `Gilded Ghoda`, `Gloryheath Lynx`, `Guardian Sunmare`, `Haunted Hellride`, `Hulldrifter`, `Lagorin, Soul of Alacria`, `Ripclaw Wrangler`, `Roadside Assistance`, `Skybox Ferry`, `Spotcycle Scouter`, `Thopter Fabricator`, `Thundering Broodwagon`, `Unswerving Sloth`, `Venomsac Lagac`.
  - **Batch C (23/29):** `Aetherjacket`, `Agonasaur Rex`, `Camera Launcher`, `Cryptcaller Chariot`, `Diversion Unit`, `Earthrumbler`, `Gastal Blockbuster`, `Greenbelt Guardian`, `Hazard of the Dunes`, `Howler's Heavy`, `Keen Buccaneer`, `Marshals' Pathcruiser`, `Mindspring Merfolk`, `Pacesetter Paragon`, `Prowcatcher Specialist`, `Rangers' Aetherhive`, `Rocketeer Boostbuggy`, `Sabotage Strategist`, `Scrap Compactor`, `Scrounging Skyray`, `Sita Varma, Masked Racer`, `Skystreak Engineer`, `Thunderhead Gunner`.
  - **Batch E fill (3/3):** `Broadside Barrage`, `Broodheart Engine`, `Wretched Doll`.
- **Cards needing shared engine primitives (10 / 64):**
  1. `Molt Tender` (D) — Graveyard-exile mana abilities (CR 605.1a / 605.3b).
  2. `Pit Automaton` (D) — Nonmana stack-ability activation trigger + copying (CR 602.2 / 605.3b / 707.10).
  3. `Skyseer's Chariot` (C) — `NameFilter::Nonland` unification (`EntryChoiceKind::NonlandCardName`, CR 201.4) + activation cost increases across battlefield (including `mana_abilities`) and off-battlefield zones (CR 602.2b / 601.2f / 605.3b).
  4. `Radiant Lotus` (C) — Variable-count (`1+`) incremental sacrifice cost + `Paid(How).count()` token/LKI-safe fast path + `AddOneColorManaValue` reading frame `chosen_value`.
  5. `Winter, Cursed Rider` (C) — `PaymentCost::ExileFromGraveyardX` (announcing X in `0..=N`).
  6. `Basri, Tomorrow's Champion` (C) — Exert activation cost (`How::Exerted`) + `EffectDuration::YourNextUntapStep` (exerter's next untap step, CR 701.39a).
  7. `Adrenaline Jockey` (C) — `Condition::PlayerTurn(PlayerSelector)` (for "if it's not their turn").
  8. `Riverchurn Monument` (C) — Per-player count evaluation in `Effect::MillCards` (`per_player: bool`) preserving one simultaneous `EventBatch`.
  9. `Cloudspire Coordinator` (B) — `EffectValue::PermanentsEnteredThisTurn(CardPredicate)` reading `TurnState.entered_this_turn`.
  10. `Fearless Swashbuckler` (B) — `TurnState.attacks_this_combat` + `Condition::AttackedThisCombat(CardPredicate)`.
- **Cards waiting on other Tasks' authority:** None in this 64-card cohort.

---

## Shared mechanisms

### M1. Graveyard-exile mana abilities (`Molt Tender`)

- **CR:** 605.1a, 605.3b, 601.2g–h (an activated ability that could add mana, doesn't target, and isn't a loyalty ability is a mana ability even when its cost exiles a card from a graveyard; it resolves immediately off the stack).
- **External precedent:**
  - **Phase:** `crates/engine/src/game/mana_abilities.rs:4033` (`pay_selected_mana_ability_exile_cost` handles interactive selected-card exile from graveyard during mana ability activation); `mana_abilities.rs:8153-8166` (`cost_axis_conditional_arms_read_their_typed_zone_fields`) explicitly tests that exiling from graveyard (citing `Molt Tender`, `Jack-o'-Lantern`, `Deathrite` non-targeted cousins) stays a mana ability while exiling from library disqualifies it.
  - **Forge:** `forge-gui/res/cardsfolder/m/molt_tender.txt` (`A:AB$ Mana | Cost$ T ExileFromGrave<1/Card> | Produced$ Any`); `forge-game/src/main/java/forge/game/cost/CostExile.java` handles graveyard exile in `CostPayment` without moving the ability to the stack.
  - **XMage:** `Mage.Sets/src/mage/cards/m/MoltTender.java:35-37` (`AnyColorManaAbility` + `ExileFromGraveCost(new TargetCardInYourGraveyard())`).
- **Single owner:** `ActivatedAbilityDefinition::mana_parts()` (`managym/state/src/card.rs:1602`), `Game::mana_sources` / `PaymentModel` / `Obligation` (`managym/src/flow/mana.rs`), and interactive mana-cost payment in `managym/src/flow/payment.rs`.
- **Managym choice:** Remove the `self.has_graveyard_exile_cost()` blanket exclusion in `ActivatedAbilityDefinition::mana_parts()` (still excluding combinations with a second chosen battlefield cost like chosen-tap + graveyard-exile unless unified). Add a graveyard-exile resource track to `ManaActivation` (storing `graveyard_exile: Option<GraveyardExileCost>` with `count` + eligible graveyard `ObjectId`s, separate from battlefield `ChosenObjects` so hot `PaymentResources` bitsets stay compact, and marking `automatic = false` / `mana_tap_needs_decision = true`). During payment planning, reserve exiled graveyard cards in `PaymentResources` (accounting for shared graveyard pool across multiple graveyard-exile mana activations or Delve/Forage costs, and never allowing a spell's own card in graveyard or an already-reserved card to be double-spent). During execution, paying the mana ability suspends on `Decision::PayCost` (`CostComponent::ExileFromGraveyard`) to pick the exact graveyard card, exiles it, emits `AbilityActivated { stack_ability: None, .. }`, and immediately adds the chosen color off the stack.
- **Consumer projection:** Uses existing `CostComponent::ExileFromGraveyard` and `Decision::PayCost` / `ManaChoice` surfaces across `Observation`, `Scene`, `text_observation`, and `Academy`; no new columns on frozen `v11`; graveyard is public so no `known_decklist` privacy change.
- **Rust test scenarios:**
  1. `molt_tender_mana_ability_does_not_use_stack_and_cannot_be_countered` (activates during spell payment and at priority; opponent gets no response window; Stifle/Trickbind cannot target it; CR 605.3b).
  2. `molt_tender_requires_graveyard_card_and_chooses_which_card_to_exile` (unavailable with empty graveyard; with 2 distinct graveyard cards, offers both choices under `skip_trivial`, exiles only the chosen one, adds chosen color).
  3. `molt_tender_cannot_double_spend_same_graveyard_card_with_second_copy_or_delve` (two Molt Tenders with 1 card in graveyard can produce at most 1 mana total; Delve/Earthrumbler + Molt Tender share graveyard budget without double-exiling).
  4. `molt_tender_mill_then_mana_choice_and_summoning_sickness` (summoning-sick Molt Tender cannot tap for either ability; ready Molt Tender can mill a card on turn N or exile an existing graveyard card for any color).

### M2. Nonmana stack-ability activation trigger & copying (`Pit Automaton`)

- **CR:** 602.2, 605.3b, 603.7, 707.10 (mana abilities never use the stack and cannot match "an exhaust ability that isn't a mana ability"; copying an activated ability on the stack preserves announced X, modes, and payment-derived values, and lets the controller choose new targets).
- **External precedent:**
  - **Phase:** `crates/engine/src/game/triggers.rs:13068, 17219` (`GameEvent::AbilityActivated`) and `casting.rs:1586` (`!super::mana_abilities::is_mana_ability(activating_ability)` separates mana activations from stack activations).
  - **Forge:** `forge-gui/res/cardsfolder/p/pit_automaton.txt` (`Mode$ AbilityCast | ValidSA$ Activated.Exhaust+!ManaAbility | ThisTurn$ True | Execute$ EffTrigCopy` -> `DB$ CopySpellAbility | Defined$ TriggeredSpellAbility | MayChooseTarget$ True`).
  - **XMage:** `Mage.Sets/src/mage/cards/p/PitAutomaton.java:83-95` (`PitAutomatonTriggeredAbility` checks `game.getStack().getStackObject(event.getTargetId()) != null` with explicit comment `// an ExhaustManaAbility has no stack object (605.3b)` and binds `FixedTarget(event.getTargetId())` to `CopyTargetStackObjectEffect(true)`).
- **Single owner:** `GameEvent::AbilityActivated` (`managym/src/flow/event.rs:199`), `TriggerCondition::ActivatesAbility` (`managym/state/src/ability.rs:728`), `Game::trigger_context` (`managym/src/flow/triggers.rs:2097`), and `Effect::CopyTriggeringObject` (`managym/src/flow/resolution.rs:3274`).
- **Managym choice:** Extend `GameEvent::AbilityActivated` with `stack_ability: Option<PublicId>` (`Some(id)` when placed on the stack, `None` for mana abilities — zero extra enum variants, zero per-permanent state). Add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] pub nonmana_only: bool` on `TriggerCondition::ActivatesAbility` (filtering on `stack_ability.is_some()`). In `trigger_context`, bind `GameEvent::AbilityActivated { stack_ability: Some(id), .. }` -> `Some(Target::StackAbility(*id))` when `reads_triggering` is true. Verify `Effect::CopyTriggeringObject` copies `Target::StackAbility(id)` (reusing `choose_copy_targets` / `copy_stack_object`), and if the original stack ability left the stack before the delayed trigger resolves (e.g. countered by Stifle), copy from retained stack-ability LKI (CR 707.10b) or confirm existing `departed` handling covers stack abilities too.
- **Consumer projection:** `TriggerCondition::ActivatesAbility.nonmana_only` updates `ability_description.rs`, `record_vocabulary.rs`, and `observability.rs` (program token vocabulary); delayed trigger and copy retargeting reuse existing `DelayedEvent::Whenever` + `Decision::ChooseTarget` in `Observation`, `Scene`, `text_observation`, and `Academy`. Legacy `v11` untouched.
- **Rust test scenarios:**
  1. `pit_automaton_mana_only_pays_activated_abilities_not_spells` (`{C}{C}` pays exhaust/crew/equip/normal activations, refuses spell casts and ward payments).
  2. `pit_automaton_ignores_exhaust_mana_ability_and_waits_for_next_nonmana_exhaust` (Oracle ruling `[b6e1e31fbb85]`: activate Loot's or Redshift's exhaust mana ability first -> Pit Automaton's delayed trigger does NOT fire or consume; activating a nonmana exhaust ability later that turn DOES trigger and copy it).
  3. `pit_automaton_copies_targeted_exhaust_with_new_targets_and_x_value` (copies Mindspring Merfolk with X=2 drawing 2 twice, and copies a targeted exhaust like Loot's Bolt choosing a different target; copy is not a second activation so it does NOT trigger `Adrenaline Jockey`/`Rangers' Aetherhive` again).
  4. `pit_automaton_copies_even_if_original_ability_countered_and_consumes_once` (counter original exhaust ability in response -> Pit Automaton's trigger still copies it using LKI, CR 707.10b; a second exhaust ability that turn is NOT copied).

### M3. Nonland card naming unification & activation cost increases (`Skyseer's Chariot`)

- **CR:** 201.4 (choosing a nonland card name), 602.2b, 601.2f (cost increases apply before reductions to total activation cost), 605.3b (activation cost increases also apply to mana abilities of matching sources, and to activated abilities in any zone including cycling in hand and activations from graveyard).
- **External precedent:**
  - **Phase:** `crates/engine/src/game/casting.rs:15440-15455` (`RaiseCost` + `ReduceCost` aggregate ordering per CR 601.2f); `mana_sources.rs:90, 116` (`NonlandActivation` separates taxed/non-trivial mana activations from automatic taps).
  - **Forge:** `forge-gui/res/cardsfolder/s/skyseers_chariot.txt` (`DB$ NameCard | ValidCards$ Card.nonLand` + `S:Mode$ RaiseCost | ValidCard$ Card.NamedCard | ValidSpell$ Activated | Amount$ 2`).
  - **XMage:** `Mage.Sets/src/mage/cards/s/SkyseersChariot.java:37-89` (`ChooseACardNameEffect.TypeOfName.NON_LAND_NAME` + `CostModificationEffectImpl(INCREASE_COST)` checking `CardUtil.haveSameNames(activatedSource, chosenName, game) && abilityToModify.isActivatedAbility()`); `Mage.Tests/src/test/java/org/mage/test/cards/cost/modification/AbilitiesCostReductionTest.java` & `FluctuatorTest.java` (off-battlefield cycling cost modification & battlefield equip/power-up cost modification).
- **Single owner:**
  - Naming filter: `NameVocabulary` / `NameScope` (`managym/src/cards/names.rs`) + `EntryChoiceKind` (`managym/state/src/card.rs:1019`) + `EntryQuestion::decision` (`managym/src/flow/proposed_event.rs:1079`).
  - Activation pricing: `managym/src/flow/cost_modification.rs` (`price_activation_cost`, `price_card_activation_cost`, and a new shared helper for fixed `mana_abilities` called from `managym/src/flow/mana.rs:4298`).
- **Managym choice (unification slice):**
  1. Replace `NameScope.artifact_only: bool` with a 3-variant `NameFilter { Any, ArtifactOnly, Nonland }` (precomputing `nonlands: Vec<usize>` alongside `artifacts: Vec<usize>` on `NameVocabulary`, matching front-face `!types.is_land()` per CR 201.4). Add `EntryChoiceKind::NonlandCardName`. Keep legacy `v11` column `name::ARTIFACT_ONLY` frozen (`filter == NameFilter::ArtifactOnly`), while `Observation`, `Scene`, `decision_context`, `text_observation`, and `Academy` project `NameFilter` cleanly (e.g. "Choose a nonland card name").
  2. In `cost_modification.rs`:
     - Update `has_activation_price_modifiers()` (`flow/statics.rs`) to include `CostChange::Increase` modifiers.
     - In `price_activation_cost`, apply all matching `CostChange::Increase` modifiers FIRST, then all `CostChange::Reduce` modifiers (CR 601.2f / 602.2b), for both `mana_cost.x == 0` and `mana_cost.x > 0`.
     - In `price_card_activation_cost` (hand/graveyard/exile activations like Cycling, Earthrumbler-style, Unearth, etc.), also read `board.play_rules[player.0].activation_cost_modifiers` (increases then reductions) matching the off-battlefield `ObjectId` via `object_matches_predicate(..., Asker::Source(source.object))` (which already supports `SourceRelation::ChosenName`!).
     - In `mana.rs:4298`, before calling `Self::fixed_tap_payment(raw, ...)`, check if any `activation_cost_modifiers` increase the cost of `raw.mana_abilities` for `permanent` (e.g. Llanowar Elves or Sol Ring named by Skyseer's Chariot!). If taxed to cost `C > 0`, synthesize priced non-automatic `ManaActivation` entries with `cost = C` (using `ManaActivationKind::Fixed` or priced fixed activation) so the player must pay `{2}, {T}` to activate it and autotapper never treats it as free!
- **Consumer projection:** `EntryChoiceKind::NonlandCardName` registered in `record_vocabulary.rs`, `scene/replacements.rs`, `action.rs`, `decision_context.rs`, `ability_description.rs`, `text_observation.py`, and `Academy`. Legacy `v11` untouched.
- **Rust test scenarios:**
  1. `skyseers_chariot_excludes_lands_from_nonland_card_name_choices` (CR 201.4: land names like Forest/Muraganda Raceway are absent from `Decision::NameCard` scope; nonland cards including MDFCs with nonland front face are present).
  2. `skyseers_chariot_taxes_battlefield_nonmana_and_mana_abilities_including_fixed_tap` (naming Llanowar Elves makes `{T}: Add {G}` cost `{2}, {T}`; naming Pit Automaton makes both `{T}: Add {C}{C}` and `{2}, {T}` cost `{2}` more; naming an opponent's creature taxes opponent too — `who: Actor::AnyPlayer`).
  3. `skyseers_chariot_taxes_cycling_in_hand_and_graveyard_activations` (naming `Skybox Ferry` raises its hand Cycling `{2}` to `{4}` as well as its battlefield Crew 2 to `{2}` + Crew 2; naming `Afterburner Expert` does NOT tax its triggered graveyard return, only activated abilities).
  4. `skyseers_chariot_increase_applies_before_reduction` (CR 601.2f: Skyseer's Chariot `{+2}` + Biomancer's Familiar / Training Grounds `{-2}` yields net `{0}` change, never losing the reduction first).

### M4. Exert activation cost & exerter's-next-untap duration (`Basri, Tomorrow's Champion`)

- **CR:** 701.39a–b (to exert a permanent, you choose to have it not untap during *your* next untap step; a permanent can be exerted even if already exerted, and multiple exerts before your next untap step all expire during that same untap step).
- **External precedent:**
  - **Phase:** `crates/engine/src/game/casting.rs:31827`, `mana_abilities.rs:6041, 10657, 11015`, `ability_cost.rs:650, 754, 841` (`AbilityCost::Exert`), `triggers.rs:13078` (`GameEvent::CreatureExerted`).
  - **Forge:** `forge-gui/res/cardsfolder/b/basri_tomorrows_champion.txt` (`Cost$ W T Exert<1/NICKNAME>`); `forge-game/src/main/java/forge/game/cost/CostExert.java:81-101` (`canPay` always true for self-exert; `doPayment` calls `targetCard.exert(payer)`).
  - **XMage:** `Mage/src/main/java/mage/abilities/costs/common/ExertSourceCost.java:31-48` (`canPay` returns true; `pay` fires `BECOMES_EXERTED` and adds `DontUntapInControllersNextUntapStepTargetEffect` keyed to the exerting player); **`Mage.Tests/src/test/java/org/mage/test/cards/abilities/keywords/ExertTest.java:205-238`** (`stolenExertCreatureShouldUntapDuringOwnersUntapStep`, issue #3183 — critical CR 701.39a edge case!).
- **Single owner:** `How::Exerted` (`managym/state/src/payment.rs:43`), `EffectDuration::YourNextUntapStep` (`managym/state/src/effect.rs:845`), cost execution in `managym/src/flow/payment.rs`, untap-step expiry in `managym/src/flow/effects.rs` / `turn.rs`.
- **Managym choice:**
  - Add `How::Exerted` so `Basri`'s cost is simply `PaymentCost::source(How::Exerted)` alongside `PaymentCost::source(How::Tapped)` and `ManaCost::parse("{W}")` (no bespoke `PaymentCost::Exert` variant).
  - Add `EffectDuration::YourNextUntapStep` (distinct from `ControllersNextUntapStep`! `YourNextUntapStep` expires after `effect.controller`'s next untap step rather than the affected permanent's current controller's untap step, and skips untapping only during `effect.controller`'s untap step — matching CR 701.39a and XMage issue #3183!).
  - Paying `How::Exerted` records the contribution on `PaymentReceipt`, emits `GameEvent::PermanentExerted` (if needed for future triggers, or records via contribution/effect), and pushes `ContinuousEffect { affected: Object(source), controller: payer, modification: Restriction(DoesntUntap), duration: YourNextUntapStep }` (reusing the existing `DoesntUntap` layer restriction, never a new `Permanent` field!). Because `canPay` is always true for a battlefield source, untapping Basri and exerting it a second time in the same turn is legal and both records expire on the same next untap step (CR 701.39b).
- **Consumer projection:** Append duration code `11` for `YourNextUntapStep` in `shared_effects.rs`; add labels in `ability_description.rs`, `effect_execution.rs`, `record_vocabulary.rs`, `scene/mod.rs` (`AnswerLabel`), `manabot/semantic/text_observation.py`, and `academy/ui/src/lib/board/inspect.ts`. Legacy `v11` untouched.
- **Rust test scenarios:**
  1. `basri_exert_skips_next_untap_step_then_untaps_following_turn` (activate `{W}, {T}, Exert Basri` -> creates 1/1 white Cat with lifelink; stays tapped on controller's next untap step; untaps normally on the untap step after that).
  2. `basri_exerted_twice_same_turn_expires_on_same_next_untap_step` (CR 701.39b: exert, untap with an effect, exert again -> still skips only ONE untap step, untapping on the second).
  3. `basri_stolen_and_exerted_untaps_on_owners_untap_step` (XMage #3183 / CR 701.39a: opponent steals Basri until EOT, exerts it, returns it at EOT -> Basri DOES untap on its owner's next untap step!).
  4. `basri_cycling_grants_cats_hexproof_and_indestructible` (cycling Basri triggers above draw, grants Cats you control hexproof + indestructible UOT; non-Cats unaffected).

### M5. Variable-count sacrifice, frame-chosen mana color, & Exile-X-from-graveyard (`Radiant Lotus`, `Winter, Cursed Rider`)

- **CR:** 602.2b, 107.1c, 107.3a, 605.1a (`Radiant Lotus` targets a player so it is NOT a mana ability and uses the stack; `Winter` announces `X` in `0..=N` where `N` is matching artifact cards in your graveyard).
- **External precedent:**
  - **Phase:** `crates/engine/src/game/casting_costs.rs` / `mana_abilities.rs:6049` (interactive variable-count non-mana cost selection).
  - **Forge:** `forge-gui/res/cardsfolder/r/radiant_lotus.txt` (`Cost$ T Sac<X/Artifact> | XMin$ 1 | Chooser$ You | ValidTgts$ Player | Amount$ Count$xPaid * 3`); `forge-gui/res/cardsfolder/w/winter_cursed_rider.txt` (`Cost$ 2 U B T ExileFromGrave<X/Artifact>` + `SVar:X:Count$xPaid`).
  - **XMage:** `Mage.Sets/src/mage/cards/r/RadiantLotus.java:35-87` (`SacrificeXTargetCost(filter, true, 1)` + `TargetPlayer` + controller chooses color, target player receives `3 * sacrificed.size()`); `Mage.Sets/src/mage/cards/w/WinterCursedRider.java:61-66` (`ExileXFromYourGraveCost(FILTER_CARD_ARTIFACTS)`).
- **Single owner:** `SacrificeCost` (`managym/state/src/card.rs:1934`), `PaymentCost::ExileFromGraveyardX` (`managym/state/src/ability.rs:2503`), incremental cost payment (`managym/src/flow/payment.rs` + `flow/play.rs`), and resolution reads (`managym/src/flow/resolution.rs:721, 5132`).
- **Managym choice:**
  - **5a (`Radiant Lotus`):**
    1. Add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] pub one_or_more: bool` to `SacrificeCost` (with `count: 1`). When `one_or_more` is true, `CostComponent::Sacrifice` works incrementally like `TapPower` / `ExileFromGraveyardSymbols`: offers each eligible remaining artifact AND, once `>= 1` artifact is reserved, offers `Finish paying` (`Action::FinishPaying` / `StopSelecting`); all reserved permanents are sacrificed simultaneously on payment commit and recorded in `PaymentReceipt` as `How::Sacrificed` (notice Radiant Lotus CAN sacrifice itself since it is an artifact!).
    2. In `resolution.rs:721` (`objects()`), add a fast path for `ObjectSelector::Paid(how)` with `zone.is_none()` returning `Some(self.frame?.spent.paid_as(*how).count() as i32)` (parallel to `ObjectSelector::Moved`!) so sacrificed tokens or replacement-exiled artifacts still count!
    3. In `resolution.rs:5132` (`Effect::AddOneColorManaValue`), pass `frame.chosen_value.as_deref().or_else(|| self.source_permanent_id(frame).and_then(|s| self.live_permanent(s).chosen.as_deref()))` (matching `statics.rs:1740`), so `Radiant Lotus` composes cleanly with ZERO new `Effect` variants: `TargetClause(TargetSpec::player())` -> `ChooseValue(Color)` -> `ForPlayer(TargetClause(0), AddOneColorManaValue { amount: 3 * Paid(Sacrificed).count(), chosen_color: true })`! Because it has a target, `mana_parts()` returns `None` automatically (CR 605.1a).
  - **5b (`Winter, Cursed Rider`):**
    1. Add `PaymentCost::ExileFromGraveyardX { predicate: CardPredicate }` (parallel to `PaymentCost::RemoveCountersX { kind }`).
    2. Include it in `ActivatedAbilityDefinition::announces_x()` and `activation_x_bounds()` (`0..=matching_graveyard_cards` — X=0 is legal per CR 107.1c!).
    3. Lower to `CostComponent::ExileFromGraveyard { predicate, remaining: x }` when `x > 0` (empty when `x == 0`), reusing the existing incremental graveyard-exile payment step!
- **Consumer projection:** `ExileFromGraveyardX` and `SacrificeCost.one_or_more` update `ability_description.rs`, `record_vocabulary.rs`, `action.rs`, `observability.rs`, and `Scene` finish-paying labels; no new columns on frozen `v11`.
- **Rust test scenarios:**
  1. `radiant_lotus_uses_stack_sacrifices_one_or_more_including_self_and_tokens` (cannot activate with 0 artifacts; can sacrifice 1, 2, or 3 including Radiant Lotus itself and Treasure/Servo tokens; uses stack and can be countered; controller chooses color, target player receives `3 * N` mana; fizzles if target player gains hexproof).
  2. `winter_cursed_rider_exiles_x_artifacts_including_zero_and_stacks_ward_when_artifact` (Oracle rulings `[83b6d0db4543]`, `[6e6281d45489]`: X=0 legal and exhausts without exiling; X=2 exiles 2 chosen artifacts and gives other nonartifact creatures -2/-2 while sparing Winter and artifact creatures; turning Winter into an artifact gives it two separate Ward—Pay 2 life triggers!).

### M6. Compact composable history, turn, & per-player primitives (`Cloudspire Coordinator`, `Fearless Swashbuckler`, `Adrenaline Jockey`, `Riverchurn Monument`)

- **CR:** 508.4 & 603.4 (intervening-if "attacked this combat"), 608.2c & 701.13a (simultaneous mill with per-player counts), 109.5 / 603.4 ("if it's not their turn"), 400.7 (permanents that entered this turn, counting dual Mount+Vehicle once).
- **External precedent:**
  - **Phase:** `triggers.rs` tracks combat-scoped attackers and active-player checks; `casting.rs` evaluates history conditions against turn/combat ledgers.
  - **Forge:** `cloudspire_coordinator.txt` (`Count$ThisTurnEntered_Battlefield_Mount.YouCtrl,Vehicle.YouCtrl`); `adrenaline_jockey.txt` (`ValidActivatingPlayer$ Player.!Active`); `riverchurn_monument.txt` (`RepeatEach | RepeatPlayers$ Targeted` with `Count$ValidGraveyard`); `fearless_swashbuckler.txt` (`NoResolvingCheck$ True` — shortcut we must NOT copy!).
  - **XMage:** `FearlessSwashbuckler.java:78-120` (`FearlessSwashbucklerWatcher` resets on `COMBAT_PHASE_POST` and sets `pirateAttacked`/`vehicleAttacked` on `ATTACKER_DECLARED`, allowing one Pirate+Vehicle to satisfy both and preserving true intervening-if across removal before resolution); `RiverchurnMonument.java:79-87` (targets `0..=all` players, mills each by their graveyard size).
- **Single owner:**
  - `EffectValue::PermanentsEnteredThisTurn(Box<CardPredicate>)` (`state/src/ability.rs`, evaluated in `flow/value.rs` from `state.turn.entered_this_turn`, sharing the exact filter helper with `Condition::PermanentsEnteredThisTurnAtLeast`, and declaring `HistoryReads::ENTERED_PERMANENTS`).
  - `TurnState.attacks_this_combat: Vec<ObjectId>` (`flow/turn.rs`, cleared at combat start / end of combat) + `Condition::AttackedThisCombat(CardPredicate)` (`state/src/ability.rs`, checked in `flow/statics.rs` via `recorded_object_matches_predicate`, with `HistoryReads::ATTACKS`).
  - `Condition::PlayerTurn(PlayerSelector)` (`state/src/ability.rs`, checked in `flow/statics.rs` / `flow/resolution.rs`: active player matches the selected player; `Condition::Not(PlayerTurn(TriggeringPlayer))` encodes "if it's not their turn").
  - `Effect::MillCards { per_player: bool, .. }` (`state/src/ability.rs`, `flow/resolution.rs:2902`: when `per_player` is true, evaluates `count` with each target player as `You` before emitting one simultaneous `EventBatch` of `ProposedEvent::Mill`, matching `EachPlayerChooses.per_chooser`).
- **Consumer projection:** New `EffectValue`/`Condition` variants and `MillCards.per_player` registered in `ability_description.rs`, `record_vocabulary.rs`, `history_reads.rs`, `observability.rs`, and `ContextRead` exhaustiveness checks (`e03ee8cfdd`). Zero new `v11` columns.
- **Rust test scenarios:**
  1. `cloudspire_coordinator_counts_mounts_and_vehicles_entered_this_turn_once_each` (Mount, Vehicle, departed Vehicle, and dual Mount+Vehicle -> dual type counts ONCE, not twice; opponent's entries excluded; scry 2 on ETB).
  2. `fearless_swashbuckler_single_pirate_vehicle_and_multi_combat_reset` (Oracle ruling `[976b4526819c]`: single creature that is both Pirate and Vehicle triggers draw 3 / discard 2; removing attacker before trigger resolves still resolves per CR 603.4; in a second combat phase of the same turn with only a Pirate attacking, does NOT trigger!).
  3. `adrenaline_jockey_damages_off_turn_caster_including_controller_and_grows_on_exhaust` (opponent casts instant on your turn -> opponent takes 4; you cast instant on opponent's turn -> YOU take 4; casting on own turn -> 0; your exhaust activation puts +1/+1 counter before exhaust resolves).
  4. `riverchurn_monument_targets_zero_one_or_both_players_and_mills_simultaneously` (0 targets legal and still exhausts; targeting both players with graveyard sizes 5 and 2 mills 5 and 2 in one simultaneous event batch, reading each player's own pre-mill graveyard size).

---

## 2. Implementation Slices (Riskiest Primitive First)

All card tests live in `managym/cards/tests/cards/dft.rs` (Cargo target `--test d_g`, filter `dft::`). Run Cargo serially with `CARGO_BUILD_JOBS=2` and `--test-threads 2`.

### Slice 0 — Fix `HEAD` compile regression (0 cards)
- DONE in 7f7eccf1f3 (`cargo check -p managym-state` clean). Next: Slice 1 (M1 Molt Tender, M2 Pit Automaton).
- Slice 1 M2 DONE (Pit Automaton + `AbilityActivated.stack_ability` + `ActivatesAbility.nonmana_only`; test `dft::exhaust::pit_automaton_copies_next_nonmana_exhaust_once` passes). Remaining: M1 Molt Tender (Oracle: G, 1/1 Insect Druid, scryfall f800bf4e-4bfb-45b6-950b-c76952f52bb1; `{T}: Mill a card.` / `{T}, Exile a card from your graveyard: Add one mana of any color.`). Plan: add graveyard-exile track to `ManaActivation` (mana.rs ~953; built ~4290; obligations ~1000; executed ~7050), drop `has_graveyard_exile_cost` gate in `mana_parts` (card.rs:1609), also impact.rs:623. Still to do for M2: countered-original (LKI) test, Oracle rulings, description tests.

- M1 pass-3 finding (no code yet): the planner (`managym/src/flow/mana.rs`) searches `PaymentSearchState{pool,life,resources,obligations}` (witness ~2400-2530); `Obligation::Choose` is PermanentId-only, so graveyard exile cannot reuse it. Design: add `graveyard_exile: u16` to `ManaActivation`; push `Obligation::ExileGraveyard(n)` in `obligations()` before mana; thread a `graveyard: u32` budget through `PaymentSearchState` like `life` (initial = graveyard size minus delve reservation, see delve code ~5791-6150 `sacrifice_feeds_graveyard`); add `PaymentStep::ExileGraveyard` and have the executor (~7150, `perform_automatic_tap`/activation path) prompt via `CostComponent::ExileFromGraveyard` in payment.rs. Interchangeable cards => count budget only (avoids N! branching). Then drop gate at card.rs:1609 and impact.rs:623. Start by grepping every `life:` use in PaymentSearchState construction and copy each for `graveyard`.

- Pass 4: M1 Molt Tender DEFERRED (architecture): graveyard-exile mana cost needs a `graveyard_remaining` field on `Decision::ManaUpfront` (~65 sites: decision.rs, scene/choices.rs, continuation.rs, action.rs, coupled.rs, decision_context.rs) plus the planner budget above; also `ManaUpfrontActivation.graveyard_exile`. Escalate/finish last. Batch E cards `Broadside Barrage`, `Broodheart Engine`, `Wretched Doll` DONE with tests (`dft::batch_e_private_zones`); Oracle fetched from api.scryfall.com (works from here). Still owed for them: fizzle ruling witness (48919b58903f), surveil decision test, scryfall/printings/rulings refresh in Slice 7.

### Slice 1 — Batch D closure: M1 (`Molt Tender`) & M2 (`Pit Automaton`) (2 cards)
- Implement M1 (graveyard-exile mana abilities in `card.rs`, `mana.rs`, `payment.rs`) and M2 (`AbilityActivated.stack_ability`, `ActivatesAbility.nonmana_only`, `trigger_context`, stack-ability copy LKI).
- Delete/remove `has_graveyard_exile_cost()` gate in `ActivatedAbilityDefinition::mana_parts()`.
- Author `Molt Tender` and `Pit Automaton` in `managym/cards/src/dft.rs` + directed tests in `dft.rs` and engine tests in `managym/src/flow/mana/tests/manual_payment.rs` & `managym/src/flow/resolution_tests.rs`.
- **Checks:**
  ```sh
  (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test d_g -E 'test(dft::molt_tender) | test(dft::pit_automaton)')
  (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-engine --lib -E 'test(mana) | test(resolution_tests)')
  ```

### Slice 2 — Unification + M3: `NameFilter` & cross-zone/mana activation cost increases (`Skyseer's Chariot`) (1 card)
- Unify `NameScope.artifact_only: bool` -> `NameFilter::{Any, ArtifactOnly, Nonland}` in `managym/src/cards/names.rs` (delete `NameScope.artifact_only` field; preserve frozen `v11` `ARTIFACT_ONLY` column projection).
- Add `EntryChoiceKind::NonlandCardName` and support `CostChange::Increase` across battlefield `activated_abilities`, fixed `mana_abilities`, and off-battlefield `price_card_activation_cost`.
- Author `Skyseer's Chariot` + directed tests (including Llanowar Elves fixed mana tap tax, hand Cycling tax, nonland naming filter, increase-before-reduction).
- **Checks:**
  ```sh
  (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test d_g -E 'test(dft::skyseers_chariot)')
  (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-engine --lib -E 'test(naming_tests) | test(cost_modification)')
  ```

### Slice 3 — M5: Variable sacrifice, frame-chosen mana color, & `ExileFromGraveyardX` (`Radiant Lotus`, `Winter, Cursed Rider`) (2 cards)
- Implement `SacrificeCost.one_or_more`, `objects(Paid(how))` fast path, `AddOneColorManaValue` reading `frame.chosen_value`, and `PaymentCost::ExileFromGraveyardX`.
- Author `Radiant Lotus` and `Winter, Cursed Rider` + directed tests.
- **Checks:**
  ```sh
  (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test d_g -E 'test(dft::radiant_lotus) | test(dft::winter_cursed_rider)')
  ```

### Slice 4 — M4: Exert activation cost & `YourNextUntapStep` (`Basri, Tomorrow's Champion`) (1 card)
- Implement `How::Exerted`, `EffectDuration::YourNextUntapStep` (duration code 11 across `shared_effects.rs`, `text_observation.py`, `academy/ui/src/lib/board/inspect.ts`), and exert cost execution.
- Author `Basri, Tomorrow's Champion` + directed tests (including double-exert and stolen-creature XMage #3183 test).
- **Checks:**
  ```sh
  (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test d_g -E 'test(dft::basri)')
  (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)')
  ```

### Slice 5 — M6 (`PlayerTurn`, `MillCards.per_player`) + Batch C closure (25 cards)
- Implement `Condition::PlayerTurn(PlayerSelector)` and `Effect::MillCards.per_player`.
- Author remaining 25 Batch C cards: `Adrenaline Jockey`, `Aetherjacket`, `Agonasaur Rex`, `Camera Launcher`, `Cryptcaller Chariot`, `Diversion Unit`, `Earthrumbler`, `Gastal Blockbuster`, `Greenbelt Guardian`, `Hazard of the Dunes`, `Howler's Heavy`, `Keen Buccaneer`, `Marshals' Pathcruiser`, `Mindspring Merfolk`, `Pacesetter Paragon`, `Prowcatcher Specialist`, `Rangers' Aetherhive`, `Rocketeer Boostbuggy`, `Sabotage Strategist`, `Scrap Compactor`, `Scrounging Skyray`, `Sita Varma, Masked Racer`, `Skystreak Engineer`, `Thunderhead Gunner`, `Riverchurn Monument`.
- **Non-trivial Forge/XMage scenarios to test in `dft.rs`:**
  - `Aetherjacket`: `another: true` target exclusion survives self-sacrifice cost; sorcery timing only.
  - `Agonasaur Rex` & `Howler's Heavy`: cycling trigger resolves before cycling draw; cycling legal with 0 targets / countering cycling vs trigger independently (`[07128e3a98c4]`, `[09c89ed84d6c]`, `[d94f31510b2c]`).
  - `Cryptcaller Chariot` & `Scrounging Skyray`: batch discard of 2+ cards creates that many *tapped* Zombies / +1/+1 counters in one trigger.
  - `Gastal Blockbuster`: reflexive trigger (`[8d622c8aec6c]`) — no target on ETB; target chosen only after optional sacrifice; opponent can respond to reflexive trigger.
  - `Marshals' Pathcruiser` & `Rocketeer Boostbuggy`: Exhaust makes them an artifact creature *indefinitely* (`EffectDuration::Indefinite`), surviving cleanup step without crew.
  - `Mindspring Merfolk`: Exhaust X=0 legal (draws 0, still counters Merfolk); X=2 draws 2 and counters all controlled Merfolk simultaneously.
  - `Sabotage Strategist`: `Per::Batch` attack trigger debuffs only the creatures attacking *you* (using `ObjectSelector::Remembered`).
  - `Sita Varma, Masked Racer` (XMage `SitaVarmaMaskedRacer.java`): X counters added BEFORE reading Sita Varma's power; optional yes/no choice (`Effect::Modal`); negative power allowed (`ALLOW_NEGATIVE` / CR 107.1b); LKI power if Sita Varma dies in response; later buffs don't change snapshotted base P/T.
  - `Thunderhead Gunner`: sorcery-speed, once-per-turn (independent of Exhaust, resets next turn).
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test d_g -E 'test(dft::)'`

### Slice 6a — M6 (`PermanentsEnteredThisTurn`, `AttackedThisCombat`) + Batch B Mounts & Pilots (15 cards)
- Implement `EffectValue::PermanentsEnteredThisTurn(Box<CardPredicate>)` and `TurnState.attacks_this_combat` + `Condition::AttackedThisCombat(CardPredicate)`.
- Author 15 Batch B cards:
  - 9 Saddle Mounts: `Brightfield Glider`, `Brightfield Mustang`, `Bulwark Ox`, `Dracosaur Auxiliary`, `Gilded Ghoda`, `Gloryheath Lynx`, `Guardian Sunmare`, `Lagorin, Soul of Alacria`, `Unswerving Sloth`, `Venomsac Lagac` (10 Mounts).
  - 5 Pilot / history / trigger cards: `Back on Track`, `Cloudspire Coordinator`, `Defend the Rider`, `Dynamite Diver`, `Fearless Swashbuckler`.
- **Non-trivial scenarios to test in `dft.rs`:**
  - `Brightfield Mustang` & `Unswerving Sloth`: untapping on saddled attack does not remove from combat or allow a second attack; `Unswerving Sloth` untaps tapped saddlers for later crew/block use.
  - `Bulwark Ox`: sacrifice protects ONLY creatures with counters at resolution (CR 611.2c — creatures gaining counters later don't get hexproof/indestructible).
  - `Dynamite Diver` (`[0c0f70f7e10a]`): Pilot +2 crew/saddle contribution does NOT change actual power (still 1/1 in combat and for power checks); death trigger deals 1 via LKI.
  - `Guardian Sunmare`: searches nonland permanent MV <= 3 directly onto battlefield (optional fail-to-find) + Ward `{2}`.
  - `Lagorin, Soul of Alacria`: up to 2 Mount/Vehicle targets, legal to target Lagorin itself.
  - `Back on Track`: reanimating a Vehicle does NOT animate it automatically; creates 1/1 Pilot token.
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test d_g -E 'test(dft::)'`

### Slice 6b — Batch B Vehicles/Aura + Batch E fill (18 cards)
- Author 15 remaining Batch B cards: `Air Response Unit`, `Apocalypse Runner`, `Boosted Sloop`, `Broadcast Rambler`, `Burner Rocket`, `Clamorous Ironclad`, `Debris Beetle`, `Haunted Hellride`, `Hulldrifter`, `Ripclaw Wrangler`, `Roadside Assistance`, `Skybox Ferry`, `Spotcycle Scouter`, `Thopter Fabricator`, `Thundering Broodwagon`.
- Author 3 Batch E fill cards: `Broadside Barrage`, `Broodheart Engine`, `Wretched Doll`.
- **Non-trivial scenarios to test in `dft.rs`:**
  - `Apocalypse Runner` (`[a8885d0fa842]`, `[3b3821938be3]`): power <= 2 checked at targeting/resolution only — pumping to 3+ afterward keeps lifelink + unblockable; activating after already blocked does not unblock it.
  - `Boosted Sloop` (`[e8f4cba67ad2]`) & `Haunted Hellride`: attack triggers fire when ANY creature you control attacks, even when the Vehicle itself is uncrewed / not attacking.
  - `Burner Rocket` (`[2a85fd1e7327]`): ETB target chosen as trigger goes on stack, so Burner Rocket cannot crew itself in time to target itself.
  - `Roadside Assistance` (`[90bacaa912e8]`): Aura can enchant an uncrewed Vehicle (stays attached when Vehicle stops being a creature!); Pilot token's actual power stays 1.
  - `Thopter Fabricator`: triggers on your second draw on opponent's turn too, not only your own turn.
  - `Broadside Barrage` (`[48919b58903f]`): fizzling sole target skips draw/discard entirely.
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test d_g -E 'test(dft::)'`

### Slice 7 — Catalog hygiene, Oracle rulings closure, stress states, & handoff checks
- Rebuild native extension: `uv run python scripts/build_managym_extension.py`.
- Refresh Scryfall snapshot & printings:
  - `uv run python scripts/refresh_card_fixture.py`
  - `uv run python scripts/cards/refresh_printings.py`
- Audit and close all 120 Oracle rulings + 30 zero-ruling keys in `managym/tests/fixtures/oracle_rulings/dft.jsonl` and `dft.none.txt`:
  - `uv run --no-project python scripts/rulings_census.py --set dft --dump-missing`
- Add `managym/examples/bench_states/dft_third.rs` (registered in `cohorts.rs`) covering the Stress shapes below.
- Run full [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks):
  ```sh
  (cd managym && CARGO_BUILD_JOBS=2 cargo fmt --all -- --check)
  (cd managym && CARGO_BUILD_JOBS=2 cargo clippy --all-targets --all-features -- -D warnings)
  (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-cards --test d_g --test catalog --test observability)
  (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine --lib --test rules_tests -E 'test(record_vocabulary) | test(effect_execution) | test(oracle_rulings) | test(mechanic_rulings)')
  uv run --no-project python scripts/card_tests.py
  uv run --extra dev pytest tests/infra/test_check_scryfall.py tests/infra/test_card_coverage_audit.py -q
  uv run --no-project python scripts/rulings_census.py --set dft
  uv run --no-project python scripts/judge_qa_census.py check
  uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q
  uv run --extra dev pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py tests/model/test_record_coverage.py tests/model/test_input_scales.py -q
  uv run --extra dev pytest tests/env/test_named_observation_layout.py -q
  uv run python scripts/cards/coverage.py report --set dft
  ```

---

## 3. Authoritative Oracle Rulings Plan (120 rulings across 34 cards + 30 zero-ruling cards)

Fetched from Scryfall (`2025-02-07` snapshot). All 120 rulings are in-scope (zero Commander/multiplayer/out-of-scope rulings).

### Shared boilerplate rulings (102 rows — reuse existing verified summaries/witnesses in `dft.jsonl`)
- **Exhaust (3 rulings × 15 cards = 45 rows):** `219b10c7e11b` (activate at normal timing), `224e7dae0556` (re-entry resets exhaust), `9255dc460374` (exhaust trigger resolves before exhaust ability). Applies to: `Adrenaline Jockey`, `Camera Launcher`, `Greenbelt Guardian`, `Hazard of the Dunes`, `Keen Buccaneer`, `Mindspring Merfolk`, `Pacesetter Paragon`, `Pit Automaton`, `Prowcatcher Specialist`, `Riverchurn Monument`, `Rocketeer Boostbuggy`, `Sabotage Strategist`, `Sita Varma, Masked Racer`, `Skystreak Engineer`, `Winter, Cursed Rider`.
- **Saddle (6 rulings × 9 Mounts = 54 rows):** `9c4cc7b34ede`, `b9ad860aba48`, `89763e13b0c1`, `99fe570c6d2e`, `41d593908984`, `47a74f83fd45`. Applies to: `Brightfield Glider`, `Brightfield Mustang`, `Bulwark Ox`, `Dracosaur Auxiliary`, `Gilded Ghoda`, `Gloryheath Lynx`, `Guardian Sunmare`, `Lagorin, Soul of Alacria`, `Unswerving Sloth`, `Venomsac Lagac` (10 Mounts — note Scryfall attaches the 6 rulings to 9 of them; `rulings_census.py --dump-missing` is authoritative for exact rows).
- **Cycling (3 rulings × 1 card = 3 rows):** `07128e3a98c4`, `09c89ed84d6c`, `d94f31510b2c` on `Agonasaur Rex` (already witnessed by `dft::cycling_trigger_resolves_before_cycling_draw`, `dft::cycling_and_cycling_triggers_are_not_spells`, `dft::webstrike_elite_cycles_without_target_and_abilities_counter_independently`).

### Card-specific rulings (12 unique rulings across 9 cards — dedicated Rust witnesses)
| Card | Ruling hash | Rule / Behavior | Planned Rust witness (`cards::dft::*`) |
|---|---|---|---|
| `Apocalypse Runner` | `a8885d0fa842` | Pumping target to power 3+ after resolution retains lifelink + unblockable | `apocalypse_runner_keeps_lifelink_and_unblockable_after_power_rises` |
| `Apocalypse Runner` | `3b3821938be3` | Activating after creature is already blocked does not unblock it | `apocalypse_runner_does_not_unblock_already_blocked_creature` |
| `Boosted Sloop` | `e8f4cba67ad2` | Any attacking creature triggers loot even if Boosted Sloop doesn't attack | `boosted_sloop_triggers_when_other_creature_attacks_uncrewed` |
| `Broadside Barrage` | `48919b58903f` | Illegal target fizzles spell; no draw/discard happens | `broadside_barrage_fizzles_without_draw_or_discard` |
| `Burner Rocket` | `2a85fd1e7327` | Cannot crew Burner Rocket in time to target itself with ETB trigger | `burner_rocket_cannot_be_crewed_in_time_for_own_etb_target` |
| `Dynamite Diver` | `0c0f70f7e10a` | Saddling/crewing does not change Dynamite Diver's actual power | `dynamite_diver_crew_bonus_does_not_change_actual_power` |
| `Fearless Swashbuckler` | `976b4526819c` | Single creature that is both Pirate and Vehicle triggers draw 3 / discard 2 | `fearless_swashbuckler_single_pirate_vehicle_and_multi_combat_reset` |
| `Gastal Blockbuster` | `8d622c8aec6c` | No target on ETB; reflexive trigger chooses target after sacrifice and allows response | `gastal_blockbuster_reflexive_trigger_targets_after_sacrifice_and_allows_response` |
| `Pit Automaton` | `b6e1e31fbb85` | Delayed trigger ignores exhaust abilities that are mana abilities (CR 605.3b) | `pit_automaton_ignores_exhaust_mana_ability_and_waits_for_next_nonmana_exhaust` |
| `Roadside Assistance` | `90bacaa912e8` | Pilot token's power does not change when crewing/saddling | `pilot_token_power_does_not_change_when_crewing` (shared) |
| `Winter, Cursed Rider` | `83b6d0db4543` | Multiple instances of ward each trigger separately | `winter_cursed_rider_exiles_x_artifacts_including_zero_and_stacks_ward_when_artifact` |
| `Winter, Cursed Rider` | `6e6281d45489` | Making Winter an artifact grants it a second Ward—Pay 2 life instance | `winter_cursed_rider_exiles_x_artifacts_including_zero_and_stacks_ward_when_artifact` |

### Zero-ruling cards (30 keys appended to `managym/tests/fixtures/oracle_rulings/dft.none.txt`)
`dft.aetherjacket`, `dft.air_response_unit`, `dft.back_on_track`, `dft.basri_tomorrows_champion`, `dft.broadcast_rambler`, `dft.broodheart_engine`, `dft.clamorous_ironclad`, `dft.cloudspire_coordinator`, `dft.cryptcaller_chariot`, `dft.debris_beetle`, `dft.defend_the_rider`, `dft.diversion_unit`, `dft.earthrumbler`, `dft.haunted_hellride`, `dft.howlers_heavy`, `dft.hulldrifter`, `dft.marshals_pathcruiser`, `dft.molt_tender`, `dft.radiant_lotus`, `dft.rangers_aetherhive`, `dft.ripclaw_wrangler`, `dft.scrap_compactor`, `dft.scrounging_skyray`, `dft.skybox_ferry`, `dft.skyseers_chariot`, `dft.spotcycle_scouter`, `dft.thopter_fabricator`, `dft.thunderhead_gunner`, `dft.thundering_broodwagon`, `dft.wretched_doll`.

---

## Stress shapes

For `card-perf` (`managym/examples/bench_states/dft_third.rs`, measuring `actions`, `step`, `characteristics`, `triggers`, `observe`, `clone`, `search` at sizes `4, 8, 16`):

1. **`dft-molt-tender-graveyard`** — `Molt Tender` (N copies) + N distinct cards in graveyard + a `{N}` spell in hand.
   - **Step:** `actions` at priority + `step:cast` (paying spell with graveyard-exile mana sources).
   - **Growth axis:** Payment planner branching and graveyard-exile resource reservation across `N` Molt Tenders × `N` graveyard cards (must not explore `N!` permutations of interchangeable graveyard cards).
2. **`dft-skyseer-tax-board`** — `Skyseer's Chariot` (naming `Llanowar Elves` / `Skybox Ferry`) beside `N` taxed Llanowar Elves on battlefield + `N` taxed Skybox Ferries in hand + `N` lands.
   - **Step:** `actions` + `characteristics` + `step:activate`.
   - **Growth axis:** Per-permanent `mana_abilities` tax conversion and off-battlefield `price_card_activation_cost` evaluation as `N` taxed permanents and hand cards grow.
3. **`dft-radiant-lotus-sac`** — `Radiant Lotus` beside `N` distinct-counter/distinct-type artifacts (preventing full interchangeability collapse).
   - **Step:** `actions` + `step:activate` (opening incremental `one_or_more` sacrifice choice) + `step:choice`.
   - **Growth axis:** Incremental sacrifice offer size and payment progress state across `N` distinct artifacts (must stay `O(N)` per choice, never `2^N` subset enumeration).
4. **`dft-winter-exile-x`** — `Winter, Cursed Rider` + `N` artifact cards in graveyard + `N` nonartifact creatures on board + `N` artifacts on board (all with granted `Ward—Pay 2 life`).
   - **Step:** `actions` (enumerating legal X values `0..=N`) + `step:activate` + `characteristics` (Ward grant across `N` artifacts).
   - **Growth axis:** X-announcement bounds (`0..=N`), incremental graveyard-exile reservation, and layer-6 granted-static count.
5. **`dft-pit-automaton-exhaust`** — `Pit Automaton` (with delayed nonmana exhaust watcher active) beside `N` permanents with exhaust abilities (mix of mana exhaust like `Redshift` and nonmana exhaust like `Camera Launcher` / `Mindspring Merfolk`).
   - **Step:** `step:activate` (nonmana exhaust triggering copy) + `triggers` + `observe`.
   - **Growth axis:** `AbilityActivated` event dispatch and trigger matching across `N` exhaust sources without scanning mana-only exhausts falsely.
6. **`dft-coordinator-entries`** — `Cloudspire Coordinator` after `N` Mounts/Vehicles entered this turn (mix of Mounts, Vehicles, and dual-type creatures), activating `{T}` to create `N` Pilot tokens.
   - **Step:** `step:activate` + `step:resolve` + `observe` (with `N` Pilot tokens each carrying `CombatRule::CrewSaddlePowerBonus(2)`).
   - **Growth axis:** `entered_this_turn` history scan + `N` Pilot statics feeding crew/saddle contribution evaluation.

---

## 4. Standing Invariants & Guardrails

- **Complete offers under `skip_trivial`:** Zero/excess crew & saddle contributors, `X=0` on `Winter` / `Mindspring Merfolk` / `Sita Varma`, 0/1/2 player targets on `Riverchurn Monument`, 1..=N artifact sacrifices on `Radiant Lotus`, and nonland card names on `Skyseer's Chariot` must all remain complete legal offers.
- **Compact state & `size_of` ceilings:** Keep `TurnState.attacks_this_combat` compact; box any cold fields (`Option<Box<...>>`) if `flow/game.rs` `size_of` assertions tighten.
- **Frozen compatibility:** Do NOT add columns to legacy `v11` policy inputs, do NOT break `scripts/pinned_pilot.py`, public API, or `scripts/engine_budget.py`, and do NOT modify frozen receipts/world files.
- **Context-read exhaustiveness (`e03ee8cfdd`):** Every new `Effect`, `Condition`, `EffectValue`, `PaymentCost`, and `EffectDuration` variant must declare its exact `ContextRead` and `HistoryReads` entries so layer/cache invalidation stays exact.


## Pass 5 log
- Committed Aetherjacket, Greenbelt Guardian, Keen Buccaneer, Prowcatcher Specialist (DFT 3 Batch C; 150/271). Tests: `dft::batch_c_exhaust_counters` (165 dft:: tests pass). Next: remaining simple Batch C exhaust/counter cards (Earthrumbler, Hazard of the Dunes, Pacesetter Paragon, Skystreak Engineer, Scrap Compactor…), then Slice 6b. Molt Tender (M1) still deferred to a final dedicated pass.

## Pass 6 log
- Committed Hazard of the Dunes, Pacesetter Paragon, Skystreak Engineer (153/271); 168 dft:: tests pass. Next: Scrap Compactor, Marshals' Pathcruiser, Rocketeer Boostbuggy, Mindspring Merfolk, Earthrumbler (Vehicle w/ graveyard-exile cost), then Slice 6b Vehicles. Molt Tender (M1) deferred.

## Pass 7 log
- Added Scrap Compactor, Marshals' Pathcruiser, Rocketeer Boostbuggy, Mindspring Merfolk, Earthrumbler (158/271); 174 dft:: tests pass (`dft::batch_c_vehicles_and_sacrifice`). Not tested: Boostbuggy attack Treasure, Earthrumbler end-of-turn expiry. Next: Slice 6b Vehicles (15 cards listed in plan) + remaining Batch C (Adrenaline Jockey, Agonasaur Rex, Camera Launcher, Cryptcaller Chariot, Diversion Unit, Gastal Blockbuster, Howler's Heavy, Rangers' Aetherhive, Riverchurn Monument, Sabotage Strategist, Scrounging Skyray, Sita Varma, Thunderhead Gunner). Molt Tender (M1) deferred.

## Pass 8 log
- Added 15 Slice 6b Vehicle/Aura cards (Air Response Unit … Thundering Broodwagon, Roadside Assistance) via a `vehicle()` helper (crew at activated index 0; other abilities follow); 173/271 by count; 180 dft:: tests pass. Tested: Debris Beetle, Hulldrifter, Broadcast Rambler, Ripclaw Wrangler, Broodwagon, Apocalypse Runner grant. Untested: Boosted Sloop/Haunted Hellride attack triggers, Burner Rocket self-target, Roadside Assistance on uncrewed Vehicle, Thopter Fabricator opp-turn draw, Spotcycle scry, cycling cards, Apocalypse Runner unblockable/after-block. Next: remaining Batch C (13 cards), then those witnesses, Molt Tender, Slice 7.

## Pass 9 log
- Added 8 Batch C cards (Agonasaur Rex, Camera Launcher, Cryptcaller Chariot, Diversion Unit, Howler's Heavy, Rangers' Aetherhive, Scrounging Skyray, Thunderhead Gunner); 181/271 by count. Fixed three older test files missing `nonmana_only: false` on `TriggerCondition::ActivatesAbility` (tla.rs, fin.rs, observability.rs). 6 new tests in `dft::batch_c_activation` pass; Diversion Unit has no witness yet (needs an opposing instant/sorcery on the stack).
- Remaining Batch C (5), engine surface not yet located: Adrenaline Jockey (cast trigger "if not their turn" → damage to that caster; exhaust-activation counter), Sabotage Strategist ("whenever one or more creatures attack you" -1/-0 to those attackers; exhaust {5}{U}{U}), Riverchurn Monument (any number of target players mill; exhaust mill = graveyard size), Sita Varma (exhaust X, then may set other creatures' base P/T to Sita's power), Gastal Blockbuster (may sacrifice creature/Vehicle; reflexive destroy artifact).
- Then: untested witnesses from Pass 8, Pass 7 leftovers, Molt Tender, Slice 7.

## Pass 10 log
- Authored the last 5 Batch C cards (Adrenaline Jockey, Gastal Blockbuster, Riverchurn Monument, Sabotage Strategist, Sita Varma): 186/271 by count. Added `PlayerQuantity::CardsInGraveyard` (value.rs, ability_description, cost_modification, value_tests). Adrenaline Jockey's off-turn clause = two cast triggers (You + Not(YourTurn); Opponent + YourTurn), correct for 2 players only. Sita's "you may" uses `OptionalPayment` with an empty mana cost (PayOrNot prompt). All 191 `dft::` tests pass.
- Still untested: Jockey off-turn damage, Strategist attack debuff (`ObjectSelector::Triggering` over a `Per::Batch` attack — check it binds every attacker), Riverchurn exhaust, Diversion Unit.
- Then: Pass 8/7 witnesses, Molt Tender, Slice 7.

## Pass 11 log
- Added witnesses: Jockey off-turn damage (and none on the opponent's own turn), Strategist batch debuff, Riverchurn exhaust, Diversion Unit counter. Found+fixed a real bug: `ObjectSelector::Triggering` is unbound under `Per::Batch` attacks; batch members bind via `ObjectSelector::Remembered` (Strategist now uses it).
- Note: p0 acting on p1's turn needs a `pass_priority()` first (active player holds priority).
- Next: Pass 8 witnesses (Boosted Sloop, Haunted Hellride, Burner Rocket, Roadside Assistance, Thopter Fabricator, Spotcycle, Apocalypse Runner), then Pass 7 witnesses, Molt Tender, Slice 7.

## Pass 12 log
- Audited `Per::Batch` + `ObjectSelector::Triggering` in cards/src: no other DFT card affected (only m3c.rs, a separate non-batch trigger).
- Added witnesses: Boosted Sloop loot, Haunted Hellride pump/untap (committed). 
- Next: Burner Rocket, Roadside Assistance uncrewed, Thopter Fabricator opp-turn draw, Spotcycle scry, Apocalypse Runner unblockable; Pass 7 witnesses (Boostbuggy Treasure, Earthrumbler expiry, Broadside Barrage, Wretched Doll, Aetherjacket); Molt Tender; Slice 7 (refresh scripts, rulings ledger, handoff checks).

## Pass 13 log
- Added witnesses: Burner Rocket pumps another creature (uncrewed Rocket not targetable), Roadside Assistance on an uncrewed Vehicle (lifelink + Pilot token). Both pass.
- Next: Thopter Fabricator opp-turn draw, Spotcycle scry, Apocalypse Runner unblockable; Pass 7 witnesses (Boostbuggy Treasure, Earthrumbler expiry, Broadside Barrage, Wretched Doll, Aetherjacket); Molt Tender; Slice 7 (refresh_card_fixture.py, refresh_printings.py, rulings ledger, handoff checks).

## Pass 14 log
- Added Thopter Fabricator witness (second draw on the opponent's turn makes a Thopter; first draw does not). Needed `pass_priority()` first since p1 is the active player. Passes.
- Next: Spotcycle scry, Apocalypse Runner unblockable/already-blocked; Pass 7 witnesses (Boostbuggy Treasure, Earthrumbler expiry, Broadside Barrage, Wretched Doll, Aetherjacket); Molt Tender; Slice 7 (refresh_card_fixture.py, refresh_printings.py, rulings ledger, handoff checks).

- Pass 15: Spotcycle Scouter scry witness (one bottomed, one kept on top) and Apocalypse Runner `cant_be_blocked` assertion (target yes, other creature no) in managym/cards/tests/cards/dft.rs. Both pass alone. Open: Pass 7 witnesses (Boostbuggy Treasure, Earthrumbler end-of-turn expiry, Broadside Barrage, Wretched Doll, Aetherjacket); Molt Tender; Slice 7 refresh/handoff checks.
- Pass 16: Boostbuggy attack-Treasure and Earthrumbler end-of-turn expiry witnesses (dft.rs); Broadside Barrage, Wretched Doll, Aetherjacket already had tests. Open: Molt Tender (M1); Slice 7 refresh/handoff checks + full `--test d_g -- dft::`.

## Pass 21 log
- Done (commit): lib tests compile (ManaActivation graveyard_exile in tests.rs), matcher fixed_fee_tap/counted_unit_cost require graveyard_exile==0, source equivalence compares graveyard_exile, source_bounds checks graveyard budget; Sabotage Strategist -> AttackedKind::Player; Mindspring Merfolk counters only Merfolk creatures. mana:: (169) and molt_tender (5) pass.
- Kept: delve/coupled graveyard blackout (sound, conservative); AbilityActivated emit order follows existing sacrifice/counter-cost convention (cost frame after emit).
- Open: Molt Tender spell-casting tests (a-d), Pit Automaton LKI (retarget.rs), Adrenaline Jockey PlayerTurn, Riverchurn simultaneous mill, planeswalker-attack witness for Sabotage, Forge/XMage witnesses (#5), Slices 2,3,4,6a (19 cards), Slice 7 handoff.

## Pass 23 log
- Done: Molt Tender spell-casting witnesses (a) green spell uncastable until graveyard pays, (b) two Tenders need two cards for {2}, (c) Tender + Llanowar Elves distinct sources (Birds not in catalog). molt_tender 8/8 pass.
- Open: (d) Tender + Delve (Teval, tdm) shared graveyard budget; then Pit Automaton LKI, Adrenaline Jockey PlayerTurn, Riverchurn simultaneous mill, Sabotage planeswalker witness, Forge/XMage witnesses, Slices 2,3,4,6a, Slice 7.

### Pass 25/26 — M2 countered-original LKI (DONE; Departed enum {Spell,Ability} in state/stack_object.rs, field `departed`, serialized key unchanged `departed_spell`; captured in remove_stack_ability; witness expects 1 counter)
- Added failing witness `dft::exhaust::pit_automaton_copies_an_exhaust_ability_countered_in_response` (dft.rs, mod exhaust). Result today: 0 counters (original countered → no copy). Gap is real. NOT ignored; next pass must make it pass before any push.
- Design: `departed_spell: Option<Arc<CopiableSpell>>` is spell-only (state/src/stack_object.rs:77,218; flow/trigger.rs:81; zones.rs:2079 `retain_departed_spell`). Plan: generalize to a departed stack object — enum `Departed { Spell(CopiableSpell), Ability(StackObject) }` threaded through `prepare_copy` None-branch (retarget.rs:~440), `frame_departed_spell` (retarget.rs:410), `choose_copy_targets`, `legal_spell_copy_targets`, `publish_spell_copies`, effect_execution.rs `retained_target`; capture in `remove_stack_ability` (zones.rs:1128) and wherever an ability resolves, only when a trigger's context is that StackAbility (mirror `retain_departed_spell`). Serialize only when Some (hash-stable); update interchangeable.rs:801-916.
- Note: Refueler's own trigger also fires, so test steps OrderTriggers before countering.

## Pass 27 (decision)
- HEAD did not compile for managym-cards (merge brought `CounterUnlessPays.what`; Diversion Unit lacked it). Fixed; all 220 `dft::` tests pass. Prior passes ran only engine tests, so run `cargo test --test d_g dft::` each pass.
- Item 3 DROPPED: Adrenaline Jockey keeps two cast triggers (engine is strictly 2-player). `PlayerTurn(TriggeringPlayer)` would need the triggering player plumbed into `check_intervening_if` (no frame at trigger time) for no behavior change. Existing test `adrenaline_jockey_hurts_a_caster_only_off_their_own_turn` covers it.
- Item 4 DONE as a witness only: per-player graveyard reads are order-independent, so sequential `ForEachTarget` mill is observably simultaneous; added both-players test. No `per_player` flag.
- Next: item 5 Sabotage planeswalker-attack witness, 6 Forge/XMage witnesses, 7 slices 2/3/4/6a, 8 handoff.

## Pass 28
- Item 5 done: sabotage_strategist_ignores_attackers_aimed_at_a_planeswalker; dft:: 221/221.
- Next: item 6 Forge/XMage witnesses, 7 slices 2/3/4/6a, 8 handoff.

## Pass 29
- Item 6 started: gastal_blockbuster_declining_the_sacrifice_destroys_nothing committed. Still owed from review item 5: Sita Varma edge cases, Agonasaur/Howler cycling counter independence, batch discard 2+ (Cryptcaller/Skyray), Roadside cleanup, Broodheart upkeep surveil. Then slices 2,3,4,6a (19 cards), slice 7 handoff.

## Pass 30
- Sita Varma decline witness added (sita_varma_declining_the_set_leaves_other_creatures_unchanged, passes). Still owed from item 5: Agonasaur/Howler cycling counter independence, batch discard 2+ (Cryptcaller/Skyray), Roadside cleanup, Broodheart upkeep surveil. Then item 7 (19 cards), item 8 handoff + full dft:: rerun.

## Pass 32
- Batch discard witness added (Kiora discard-2 -> Skyray +2 counters, Chariot 2 zombies; passes). Still owed from item 6: Agonasaur/Howler cycling counter independence, Roadside cleanup, Broodheart upkeep surveil. Then item 7 (19 cards), item 8 handoff + full dft:: rerun.

## Pass 33
- Broodheart upkeep surveil + Roadside cleanup witnesses added and pass. Agonasaur/Howler cycling independence is already witnessed by existing ledger tests (no new test). Item 6 DONE. Next: item 7 (19 cards slices 2,3,4,6a), item 8 handoff + full dft:: rerun.

## Pass 34
- Item 7 started: 8 Saddle Mounts authored with existing mechanisms (Brightfield Glider/Mustang, Dracosaur Auxiliary, Gilded Ghoda, Gloryheath Lynx, Guardian Sunmare, Unswerving Sloth, Venomsac Lagac); `saddled_mounts_apply_their_attack_triggers` covers Glider/Mustang/Lagac/Ghoda/Sloth; dft:: 227/227. Untested: Dracosaur target, Lynx search, Sunmare search+ward.
- Remaining 11: Bulwark Ox (needs "has any counter" predicate; CardPredicate has only with_counter(kind)/no_counters), Lagorin, Back on Track, Cloudspire Coordinator, Defend the Rider, Dynamite Diver, Fearless Swashbuckler (6a needs PermanentsEnteredThisTurn / AttackedThisCombat), Skyseer's Chariot (NameFilter), Radiant Lotus, Winter, Basri. Scryfall ids/Oracle via api.scryfall.com search `set:dft`.
- Then item 8 handoff.

- Pass 35 (this commit): AttackedThisCombat/PermanentsEnteredThisTurn/CounterPresence built; authored Ox, Lagorin, Back on Track, Coordinator, Defend the Rider, Diver, Swashbuckler (4 witnesses; Back on Track, Defend, Diver untested). Remaining 4: Skyseer's Chariot (NameFilter), Radiant Lotus, Winter, Basri. Then item 8 handoff (fixtures/printings/rulings refresh). Pre-existing: tests/cards/stx.rs `copy.spell` compile error in s_z target (not ours).

## Pass 36 result
- Built slice 4: `How::Exerted` + `EffectDuration::YourNextUntapStep` (code 11; binds only on record controller's untap step) + Basri + 3 exert witnesses + Basri cycling untested. Added witnesses for Dracosaur, Lynx (+Diver saddle bonus), Sunmare, Back on Track, Defend the Rider. dft:: 239/239.
- Remaining: Slice 2 Skyseer's Chariot (NameFilter::Nonland, cost increases), Slice 3 Radiant Lotus + Winter (one_or_more sacrifice, ExileFromGraveyardX), then item 8 handoff.

## Pass 37 result
- Slice 3 built with announced-X costs, not `one_or_more`/finish-paying: `PaymentCost::SacrificeX` and `ExileFromGraveyardX` become fixed `Sacrifice`/`ExileFromGraveyard` counts in `ActivatedAbilityDefinition::with_announced_x`, applied in `legal_activation_announcements` (play.rs). X feeds `EffectValue::X`, so no `Paid(how)` fast path is needed. `AddOneColorManaValue` reads `frame.chosen_value`. Radiant Lotus + Winter authored; `slice_3_witnesses` has 4 tests; dft:: 243/243, catalog/observability/engine filters green.
- Not tested: Winter's artifact-ward grant (ruling 6e6281d45489, two wards when Winter is an artifact); Winter's own ward; Lotus countered/hexproof target.
- Remaining: Slice 2 Skyseer's Chariot (NameFilter::Nonland, CostChange::Increase, hand/graveyard activation, mana.rs ~4298 tax), then item 8 handoff.

## Pass 38 result
- Built: `NameFilter::{Any, ArtifactOnly, Nonland}` replaces `NameScope.artifact_only` (`NameScope::artifact_only()/nonland_only()`), `EntryChoiceKind::NonlandCardName` (answer stays `EntryChoice::CardName`), `CostChange::Increase` for activated abilities on the battlefield and in hand/graveyard (increases apply before reductions, `ActivationPrice` in cost_modification.rs), `has_activation_price_modifiers` counts Increase. Skyseer's Chariot authored; `dft::skyseers_chariot` 3 tests (nonland prompt, Scrap Compactor {3}->{5} for either player, hand Cycling {2}->{4}); dft:: 246/246, catalog 38, observability 113, engine lib filters 39.
- Not built: **fixed `{T}: Add` mana-ability tax** (Llanowar Elves named by Chariot must cost {2},{T}). Raw `mana_abilities` (a bare `Mana`) feed `ManaSource.fixed` in `payment_sources` (mana.rs ~4342), `TapForMana` offers (mana.rs ~5484/5697), `tap_for_mana_action` (action.rs 1997) and the autotapper, so a FixedTap activation with cost is not enough. Plan: convert taxed fixed mana abilities into priced `ActivatedAbilityDefinition`s (costs [tap], mana_cost = tax, `Effect::add_mana`) at the layer board after `play_rules` are built, so one view feeds every consumer; price via the same `ActivationPrice` rules with `ability: None` subjects only.
- Not projected: the nonland filter is not in the v11 `name_candidates` tensor or `name_group_nonland_only` JSON (decision_context text and action labels say "Nonland names"); decide whether to add a JSON field.
- Remaining: fixed-mana tax + its test (Llanowar Elves, Pit Automaton), increase-before-reduction test (Chariot + a reducer), Winter ward-grant witness (ruling 6e6281d45489), item 8 handoff (build extension, refresh_card_fixture, refresh_printings, rulings census, Python checks).

## Pass 39 result
- Built: fixed `{T}: Add` tax. `Game::tax_fixed_mana` (statics.rs, in `finalize_characteristics`) probes `price_activation_cost` on a synthetic tap ability; if taxed, the raw `mana_abilities` become one priced activated mana ability in the finalized view. `Characteristics::has_activations` gates finalization; `payment_sources` and `producible_mana` read the finalized view. Tests: `dft::skyseers_chariot` 5 (Elves either player producible, pool pays {2} tax); dft:: 248, catalog 38, engine lib `mana` 206+26.
- Remaining: increase-before-reduction test (needs a reducer card), Winter ward-grant witness (6e6281d45489), nonland projection decision, item 8 handoff (build extension, refresh_card_fixture, refresh_printings, rulings census, Python checks). Pit Automaton already an activated ability (priced already).

## Pass 41 result (handoff)
- Extension rebuilt; printings (+19 dft rows) and Scryfall fixture refreshed; ledger gained 67 rulings + 6 zero-ruling cards; new witnesses `winter_as_an_artifact_has_a_second_ward_and_each_instance_triggers` (two wards -> OrderTriggers) and `dynamite_diver_keeps_its_own_power_while_it_saddles_and_crews`; Swashbuckler 976b4526819c is `needs: pirate-vehicle-card` (no Pirate Vehicle in catalog).
- Green: conformance, printings::, catalog scryfall::, oracle_rulings, mechanic_rulings, state_edit, dft:: 250, Python census/scryfall/text/input_scales/state_edits, pinned pilot.
- Nonland name filter not projected into frozen v11 tensor/observation JSON: skipped by default.
- Still deferred: test_record_coverage[76] (msh Teamwork bug Task), Molt Tender+Delve, Caradora 21894eb501f6, clippy 1.98, stx.rs s_z compile error, increase-before-reduction test.
