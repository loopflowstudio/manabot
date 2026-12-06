# SOS 1: Secrets of Strixhaven Foundations Plan

Task `d518ea` — first card batch toward closing **Secrets of Strixhaven (`sos`)**.

## Cohort Audit (2026-12-06, base `e0edc033d`)

`uv run --no-sync python scripts/cards/coverage.py report --set sos` reports **40 / 266** non-basic SOS identities admitted (**226 missing**; plus 5 basic lands in `lea` = 271 total identities, 30 already in `managym/cards/src/sos.rs` and 10 reprints in `vow`/`m10`/`rav`/`woe`/`khm`). Limited sheets `sos-spg` (0/10) and `sos-soa` (7/65) remain for later batches.

Re-auditing all 226 missing cards against `managym/state/src/` and `managym/src/flow/` shows that `sos.md` (written 2026-11-04) predates major landed authorities:
- **Already on `main` (verified against source):** `PaymentReceipt` (`total()`, `colors()`, `amounts()`, `entry_counters()`, `SpellOnStack.spent`, `SpellLki.spent`, `TriggeredAbilityOnStack.spent`), `EffectValue::ColorsSpentToCast` / `ManaSpentToCast` / `ExcessDamage` / `CardsDrawnThisWay`, `ObjectProperty::ManaSpent`, `Condition::TriggeringHadCounters`, `TriggerCondition::Casts { targets: SpellTargetFilter }` (Repartee), `TriggerCondition::GainsLife { nth: Some(1) }` (first life gain each turn), `TriggerCondition::PutsCountersOn { who: Actor::Any, .. }`, `TurnCount::LifeGained` / `CreaturesDied` with `layers.rs` `history` revision tracking (Infusion), `TriggerCondition::LeavesGraveyard { per: Per::Batch }`, `TargetRequirement.max_mana_value`, `Effect::PutCountersFrom` (multi-token LKI, with pre-annihilation `+1/+1`/`-1/-1` SBA LKI capture in `sba.rs:284`), `Effect::SelectCards` over `ObjectSelector::LibraryTop(EffectValue)` + `LibraryEnd::BottomRandom`, dynamic `Effect::AddMana` mana abilities, `ManaCost.monocolored_hybrid` (`{2/R}` / `{2/G}`), `StaticAbility::Flashback { mana, extra }`, `StaticAbility::Ward(PaymentCost::Discard)`, `OptionalManaPaymentX` (including `X = 0`), `WhenYouDo`, and `InsetSpell::Prepared` / `Effect::Prepare`.
- **Selected SOS 1 cohort (60 cards, all first-printed in `sos`):** closes **all 6 signature SOS mechanics** (`Prepared` 36/36, `Converge` 9/9, `Increment` 9/9, `Opus` 10/10, `Repartee` 12/12, `Infusion` 12/12) and the 6th and final SOS concrete token (`token.black_green_pest_attack`), advancing SOS from **40/266 (15.0%) to 100/266 (37.6%)**:
  - **Prepared completion (8):** Emeritus of Ideation // Ancestral Recall, Emeritus of Woe // Demonic Tutor, Grave Researcher // Reanimate, Kirol, History Buff // Pack a Punch, Leech Collector // Bloodletting, Lluwen, Exchange Student // Pest Friend, Scheming Silvertongue // Sign in Blood, Spiritcall Enthusiast // Scrollboost.
  - **Converge (9):** Arcane Omens, Archaic's Agony, Magmablood Archaic, Rancorous Archaic, Snarl Song, Sundering Archaic, Together as One, Transcendent Archaic, Wildgrowth Archaic.
  - **Increment (9):** Ambitious Augmenter, Berta, Wise Extrapolator, Cuboid Colony, Fractal Tender, Hungry Graffalon, Pensive Professor, Tester of the Tangential, Textbook Tabulator, Topiary Lecturer.
  - **Opus (10):** Colorstorm Stallion, Deluge Virtuoso, Elemental Mascot, Exhibition Tidecaller, Expressive Firedancer, Molten-Core Maestro, Muse Seeker, Spectacular Skywhale, Tackle Artist, Thunderdrum Soloist.
  - **Repartee (12):** Conciliator's Duelist, Forum Necroscribe, Graduation Day, Informed Inkwright, Inkling Mascot, Inkshape Demonstrator, Lecturing Scornmage, Melancholic Poet, Rehearsed Debater, Scolding Administrator, Snooping Page, Stirring Hopesinger.
  - **Infusion (12):** Efflorescence, Follow the Lumarets, Foolish Fate, Lumaret's Favor, Moseo, Vein's New Dean, Old-Growth Educator, Poisoner's Apprentice, Tenured Concocter, Thornfist Striker, Tragedy Feaster, Ulna Alley Shopkeep, Withering Curse.
- **Deferred to follow-up SOS batches (166 remaining main-set cards + `sos-spg` / `sos-soa`):**
  - *SOS 2 (Composing + Payment/History/Flashback):* 45 `existing_composition` cards (incl. `Terramorphic Expanse` reprint in `tsp`), remaining flashback/mana-restriction/cost-reduction/graveyard-departure history cards (`Aberrant Manawurm`, `Molten Note`, `Group Project`, `Soaring Stoneglider`, `Mana Sculpt`, `Living History`, `Primary Research`, `Wilt in the Heat`, `Ennis`, `Ark of Hunger`, `Fix What's Broken`, `Vicious Rivalry`, `Hydro-Channeler`, `Abstract Paintmage`, `Tablet of Discovery`, `Diary of Dreams`, `Orysa`, `Slumbering Trudge`, `Pterafractyl`, `Rubble Rouser`, `Ajani's Response`, `Brush Off`, etc.).
  - *SOS 3 (Structured Choices, Copies & Characteristics):* Cards touching structured choices (`Flow State`, `Pox Plague`, `Moment of Reckoning`, `Zimone's Experiment`, `Mathemagics`, `Divergent Equation`, `End of the Hunt`, `Mind Roots`, `Steal the Show`, `Practiced Offense`, `Run Behind` — keeping clear of active sibling `MTG-712` FIN 2 structured choices), `Applied Geometry`, `Fractalize`, `Great Hall of the Biblioplex`, `Resonating Lute`, `Root Manipulation`, `Rabid Attack`, `Wisdom of Ages`, `Choreographed Sparks`, `Nita`, `Zaffai`, `The Dawning Archaic`.
  - *SOS 4 (Paradigm, Elder Dragons, Planeswalkers & Collation Closure):* 5 `Paradigm` mythics, 5 Elder Dragons (`Lorehold` Miracle, `Prismari` Storm, `Quandrix` Cascade, `Silverquill` Casualty, `Witherbloom` Affinity), `Professor Dellian Fel`, `Ral Zarek, Guest Lecturer`, `Petrified Hamlet`, plus `sos-spg` (10) and `sos-soa` (58) to close Limited collation.
- **Sibling Tasks / no collision:** Active Tasks `MTG-710` (FIN 5 history/queries), `MTG-712` (FIN 2 structured choices), and `MTG-783` (linear mana payment search) do not block any of the 60 SOS 1 cards. We do not refactor the mana solver (`MTG-783`) or structured-choice continuations (`MTG-712`).

---

## Shared Mechanisms

All enum extensions append variants or skip default values in serde (`#[serde(skip_serializing_if = ...)]`) so v11 observation widths, `scripts/pinned_pilot.py`, public API, and `scripts/engine_budget.py` stay intact.

### 1. PaymentReceipt Propagation for Converge (Entry Replacements, Target Bounds, Triggering Spells, and Spell-Bound Entry Counters)

- **CR rules:** CR 601.2h (mana actually paid), CR 207.2c (Converge), CR 614.1c / 614.12 (enters-with replacement), CR 601.2c & 608.2b (target legality at announcement and resolution), CR 707.10 (spell copies inherit no mana spent and no non-copiable spell-bound entry counter grants), CR 400.7 (spell-bound grant retires if the spell leaves the stack).
- **External precedent:**
  - *Phase:* `crates/engine/src/game/casting.rs` (`obj.colors_spent_to_cast: ColoredManaCount`, `PendingEntersModifications`, `ManaSpellGrant::EntersWithCounters`) attaches entry modifications directly to the resolving spell object rather than installing a global turn-long replacement watcher.
  - *XMage:* `ColorsOfManaSpentToCastCount.java` reads `Spell::getManaCostsToPay().getUsedManaToPay()` (with stack LKI fallback); `MagmabloodArchaic.java` adds a card-specific `MagmabloodArchaicManaSpentValue` reading `"spellCast"`'s distinct colors; `WildgrowthArchaic.java` installs a `Duration.EndOfTurn` `ReplacementEffectImpl` matching `event.getTargetId().equals(spell.getSourceId())` (which must scan every ETB that turn); `SunderingArchaicTest.java` (`test_Exile`, `test_TooCostlyForExile`) tests cast-paid color count bounding the ETB target's mana value.
  - *Forge:* No precedent for `WildgrowthArchaic`; Forge reads `Card.getColorsPaid()` on entering spells.
- **Single owner & managym choice:**
  1. `ZoneEntry::replacement_frame` (`managym/src/flow/proposed_event.rs`) copies `spent: self.spell.as_ref().and_then(|s| s.payment.clone()).unwrap_or_default()` alongside `kicked` and `x`. Non-cast entries (reanimation, blink, token copies) keep an empty `PaymentReceipt` (0 colors).
  2. Thread `spent: Option<&PaymentReceipt>` into `TargetContext` (`managym/src/flow/targeting.rs:262`), `Game::targets_for_characteristics`, `Game::target_fits_clause`, and `Game::target_clause_filter` (`managym/src/flow/resolution.rs:5274`) to seed `EffectFrame::at_announcement` (supplied from `PendingTrigger.spent` during placement, `TriggeredAbilityOnStack.spent` / `SpellOnStack.spent` during resolution target recheck at `resolution.rs:1523` and `retarget.rs:122`).
  3. Append `ObjectProperty::ColorsSpent` (`managym/state/src/ability.rs`) next to `ObjectProperty::ManaSpent`, reading `PropertyValue::Number(i32::from(spell.spent.colors()))` in `Game::target_property` via `spell_info` (covering both live stack spells and `SpellLki` after departure) and `0` on non-spell objects.
  4. Add boxed cold field `#[serde(skip_serializing_if = "Option::is_none")] pub extra_entry_counters: Option<Box<Counters>>` on `SpellOnStack` (`managym/state/src/stack_object.rs`) and `SpellEntry` (`managym/state/src/permanent.rs`, keeping `SpellOnStack` compact under `game.rs` `size_of` ceilings; update `managym/src/flow/interchangeable.rs` `walk_spell_on_stack` / `SpellEntry` / `settled_spell_entry_key`). Apply in `ZoneEntry::from_spell` alongside `payment.entry_counters()`, do **not** copy in `CopySpell` (CR 707.10), and add `Effect::AddSpellEntryCounters { spell: ObjectSelector, kind: CounterKind, amount: EffectValue }`. Zero per-ETB overhead and exact `ObjectId` spell identity.
  5. **Unification — dynamic `Effect::Discard.count`:** `Effect::Discard.count` (`managym/state/src/ability.rs:2956`) is currently `usize`, whereas `Arcane Omens` requires simultaneous discard of `EffectValue::ColorsSpentToCast` cards (CR 701.8 — `Effect::Repeat` would emit separate discard events instead of one simultaneous batch). Generalize `Effect::Discard.count: usize` -> `EffectValue` (`#[serde(skip_serializing_if = "EffectValue::is_fixed_one")]`, matching `DrawCards`/`MillCards`/`LoseLife`/`PutCounters`), evaluate `self.effect_value(count, frame).max(0) as usize` in `resolution.rs:2762`, wire `Effect::Discard { count: amount, .. } => Some(amount)` into `Effect::amount_value` (`ability.rs:4530`), update `ability_description.rs`, `observability.rs`, and the ~14 existing `Effect::Discard` call sites. (`pinned_pilot/v11` plays `Gray Ogre`/`Mountain`/`Badgermole Cub`/`Forest`, none using `Effect::Discard`, and `EffectValue::Fixed` is already in `catalog_tokens()`, so pinned pilot compatibility is preserved.) Also generalize `Effect::exile_top_to_play` (`ability.rs:5092`) to accept `impl Into<EffectValue>` for `Archaic's Agony`'s `EffectValue::ExcessDamage`.
- **Rust test scenarios:**
  - `Rancorous Archaic` / `Magmablood Archaic` / `Wildgrowth Archaic`: cast with 1 vs 3 vs 5 colors (colorless excluded); twobrid `{2/R}` / `{2/G}` paid with `{2}` using two distinct colors vs `{R}`/`{G}`; reanimated/blinked/copied Archaic enters with 0 converge counters (and `Wildgrowth Archaic` dies to 0 toughness SBA).
  - `Sundering Archaic`: 2 colors exiles MV 2 permanent; 1 color cannot target MV 2 (`SunderingArchaicTest` scenarios); cost reduction/free cast limits paid colors; additional/tax costs paid in new colors increase count.
  - `Magmablood Archaic`: cast instant/sorcery with 3 colors -> +3/+0 even if triggering spell is countered before trigger resolves; stack copy does not trigger; spell cast without paying mana gives +0/+0.
  - `Wildgrowth Archaic`: creature spell cast with 3 colors enters with 3 additional +1/+1 counters; countered creature spell drops its bound counters; blinking the creature later does not re-apply counters; copying the creature spell on the stack does not copy the trigger-granted entry counters (CR 707.10).

### 2. Simultaneous Entry Batch Triggers (`TriggerCondition::EntersTheBattlefield { per: Per }` + `GameEvent::EnterBatch`)

- **CR rules:** CR 603.2c ("Whenever one or more ... enter" triggers once per simultaneous entry event), CR 603.6a (`SuppressEntersTriggers` / Torpor Orb suppresses entries before batch matching).
- **External precedent:**
  - *XMage:* `EntersBattlefieldOneOrMoreTriggeredAbility.java` implements `BatchTriggeredAbility<ZoneChangeEvent>` over `ZoneChangeBatchEvent`, filtering `toZone == BATTLEFIELD`; used directly by `SpiritcallEnthusiast.java`.
  - *Forge:* `TriggerChangesZoneAll.java` consumes `CardZoneTable` per simultaneous zone-change batch; `SimultaneousEntryTriggerTest.java` (`landEnteringAlongsideYavimayaIsAForest`, `kodamaSeesMoxDiamondThatEntersWithItButMovesFirst`, `encoredDormantSliversEachDrawForEveryCopyEnteringTogether`) proves simultaneous entrants see each other's continuous effects and enter together.
  - *Phase:* `crates/engine/src/game/triggers.rs` (`TriggerMode::ChangesZoneAll`, `batched_zone_change_batch`) groups `ZoneChanged` events per batch index and deduplicates trigger firings per batch.
- **Single owner & managym choice:** Mirror `TriggerCondition::Dies { subject, #[serde(skip_serializing_if = "Per::is_object")] per: Per }` and `GameEvent::DeathBatch`!
  - Add `#[serde(default, skip_serializing_if = "Per::is_object")] pub per: Per` to `TriggerCondition::EntersTheBattlefield` (omitted when `Per::Object`, preserving every existing definition's learning token stream!).
  - Add trigger-only `GameEvent::EnterBatch { entries: Vec<EnterRecord> }` (`EventKind::EnterBatch`, updating `managym/src/flow/interchangeable.rs` beside `DeathBatch`), emitted once per committed simultaneous battlefield-entry batch in `proposed_event.rs` containing every entrant not suppressed by `SuppressEntersTriggers` (evaluated per entrant so suppressing creatures does not drop simultaneously entering noncreature tokens).
  - Route `EntersTheBattlefield { per: Per::Batch, .. }` to `EventKind::EnterBatch` in `condition_event_kinds`, match once if any entrant in `entries` matches `subject` (respecting `WasCast` / `WasCreated` / `FromZone` wrappers), and preserve `trigger.spent` if `source_object` itself entered in the batch.
- **Rust test scenarios:**
  - `Spiritcall Enthusiast // Scrollboost`: creating two tokens simultaneously (e.g., `Awaken the Ages`) triggers preparation **once** (not twice); two separate token creations trigger twice; a non-token creature entering does not trigger; opponent's token entering does not trigger; a token copy of `Spiritcall Enthusiast` entering triggers itself; `SuppressEntersTriggers` suppressing all entering tokens prevents the batch trigger.

### 3. Second Main Phase Triggers (`TurnStep::SecondMain`)

- **CR rules:** CR 505.1a ("Only the first main phase of the turn is a precombat main phase. All other main phases are postcombat main phases"; "your second main phase" matches the turn's second main phase).
- **External precedent:**
  - *XMage:* `BeginningOfPostcombatMainTriggeredAbility.java` watches `POSTCOMBAT_MAIN_PHASE_PRE` (and notes `BeginningOfSecondMainTriggeredAbility` for post-2024 wording).
  - *Forge:* `TriggerPhase.java` matches `PhaseType.MAIN2`.
  - *Phase:* `crates/engine/src/game/triggers.rs` matches `Phase::PostCombatMain`.
- **Single owner & managym choice:** `tick.rs:364` already emits `GameEvent::StepStarted { step: StepKind::PostcombatMain }`. Append `TurnStep::SecondMain` to `TurnStep` (`managym/state/src/ability.rs`), map `StepKind::PostcombatMain => Some(TurnStep::SecondMain)` in `triggers.rs:395`, and describe it as `"second main phase"` in `ability_description.rs`.
- **Rust test scenarios:**
  - `Scheming Silvertongue // Sign in Blood`: does not trigger in first main phase; triggers at start of your postcombat main phase only if you already gained ≥ 2 life before it began (intervening-if, CR 603.4, ruling #60 — gaining life during second main phase does not retroactively trigger); does not trigger on opponent's second main phase.

### 4. Departed Graveyard-Card Target Property LKI (`Reanimate`)

- **CR rules:** CR 608.2h ("If an effect requires information from the game (such as the number of creatures on the battlefield), the answer is determined only once, when it's applied"; for Reanimate, "that card's mana value" reads the card as it existed in the graveyard before moving, not the permanent it became on the battlefield — `Grave Researcher // Reanimate` ruling #48).
- **External precedent:**
  - *Forge:* `forge-gui/res/cardsfolder/r/reanimate.txt` captures `Remembered` / `Defined$ Targeted` card's printed CMC.
  - *XMage:* `Reanimate` reads the card object's mana value before/from its card characteristics (not battlefield copy state).
  - *Phase:* No special precedent beyond card-base LKI.
- **Single owner & managym choice:** In `Game::target_property` (`managym/src/flow/resolution.rs:871`), for `Target::GraveyardCard(object)`, when `self.card_property(object, property)` returns `None` because an earlier instruction in the same resolution already moved `object` out of the graveyard, fall back without panicking to `self.state.objects.retained_base(object)` (`Self::printing_property` with printed `mana_cost.mana_value` where `X = 0` per CR 202.3e, ruling #50, ignoring any battlefield copy state per ruling #48). Never call panicking `source_base` on a target.
- **Rust test scenarios:**
  - `Grave Researcher // Reanimate`: reanimating a creature card loses life equal to its graveyard MV (including X=0 for `{X}` creatures); reanimating a Clone that enters as a copy of a higher-MV creature loses life equal to the Clone card's MV (4), not the copied permanent's MV (ruling #48); life loss happens *after* the creature is on the battlefield (so ETB triggers resolve after life loss, and if life loss kills you they don't resolve — rulings #46 & #49).

### 5. Moving Counters (`Effect::MoveCounters`) & Per-Permanent Counter Turn History (`Condition::PutCounterOnSourceThisTurn`)

- **CR rules:** CR 122.5 ("move" a counter = remove from first object and put onto second; if either cannot happen — same object, missing object, cannot receive counters — nothing is removed or put; replacement effects and triggers apply to both removal and placement), CR 609.3 (do as much as possible: moving X counters when source has `k < X` moves `k`), CR 122.6 (entry counters count as putting counters on a permanent).
- **External precedent:**
  - *Forge:* `CountersMoveEffect.java:329-366` checks `src != dest`, `dest.canReceiveCounters`, `src.canRemoveCounters`, clamps `cnum = Math.min(cmax, amount)`, removes from `src`, and routes placement through `GameEntityCounterTable.replaceCounterEffect` (so `Doubling Season` / `Vorinclex` / counter-placed triggers apply).
  - *XMage:* `MoveCountersFromSourceToTargetEffect.java:58-65` checks `src != dest` and target addability, but rejects the entire move when `count < amount` (diverging from CR 609.3 when `X > available`). `FractalTender.java` uses a game-scoped `FractalTenderWatcher` keyed by `(MageObjectReference, playerId)` watching `COUNTER_ADDED` with `amount >= 1`.
  - *Phase:* `crates/engine/src/game/triggers.rs` (`FilterProp::CountersPutOnThisTurn { actor, .. }`) tracks counter placements per permanent per turn.
- **Single owner & managym choice:**
  1. Add `Effect::MoveCounters { from: ObjectSelector, to: ObjectSelector, kind: CounterKind, count: EffectValue }` (with `observability.rs`, `record_vocabulary.rs`, `ability_description.rs` support). On resolution: resolve single live battlefield permanent for `from` and `to`; if absent, equal, or `to` cannot receive `kind`, do nothing; otherwise compute `n = available.min(requested.max(0))` and if `n > 0` emit a batch removing `n` from `from` and placing `n` on `to` via `ProposedEvent::CounterChange` (`EventCause::Effect`, `by: Some(frame.controller)`) so counter replacements (`ModifyCounters`) and `PutsCountersOn` / `LastCounterRemoved` triggers fire naturally.
  2. Generalize `TurnState.lore_counters_put_this_turn: Vec<(ObjectId, PlayerId)>` (`managym/src/flow/turn.rs:475`) to `counters_put_this_turn: Vec<(ObjectId, PlayerId, CounterKind)>`, recorded on every positive `CounterChange` (including entry counters, CR 122.6, excluding replaced-to-zero placements). Update all `TurnState` consumers (`managym/src/state/hash.rs` `CanonicalTurn`, `managym/src/flow/interchangeable.rs:490,518`, `managym/cards/tests/cards/observability.rs:759,965`). Keep `put_lore_counter_on` querying `CounterKind::Lore` and keep `Condition::PutLoreCounterOnSourceThisTurn` untouched for pinned pilots/Scene compatibility (`play_grant.rs:47`); append `Condition::PutCounterOnSourceThisTurn { kind: Option<CounterKind> }` with `ValueNeeds::SOURCE` (`ability.rs:1159`).
  3. Author Increment via a shared `increment_ability()` helper in `sos.rs`: `TriggerCondition::casts(Actor::You, CardPredicate::default())` with `intervening_if: Some(Condition::AllOf(vec![Condition::SourceMatches(CardPredicate::creature()), Condition::AnyOf(vec![Triggering.ManaSpent > This.Power, Triggering.ManaSpent > This.Toughness])]))`. (Fixes XMage's `IncrementAbility.java` omission of the noncreature check — ruling #5!)
- **Rust test scenarios:**
  - `Tester of the Tangential`: combat `OptionalManaPaymentX` -> reflexive `WhenYouDo` target choice (`ruling #69`); moving `X <= available` removes X and puts X (triggering `PutsCountersOn` like `Pensive Professor` and applying `Doubling Season` — ruling #68); paying `X > available` moves all available counters (CR 609.3); source departing before reflexive trigger resolves moves 0.
  - `Fractal Tender`: triggers at each end step (yours and opponent's) only if you put a counter on it this turn (including via Increment or entry counter); does NOT trigger if opponent put a counter on it or if no counter was placed before end step began (intervening-if, ruling #45); blinking resets its identity (CR 400.7).
  - `Increment` (all 9 cards): does not trigger when `spent <= min(power, toughness)`; triggers when `spent > power` even if `spent <= toughness`; if P/T swaps (+2/-2) while trigger is on stack so the *other* stat is now `< spent`, still resolves and adds a counter (ruling #4); if buffed so `spent <= both` before resolution, does nothing (ruling #7); noncreature permanent with Increment neither triggers nor resolves (ruling #5); resolves before triggering spell and even if triggering spell is countered (ruling #6).

### 6. `YouCastThis` Triggering-Spell Context & SOS Pest Token

- **CR rules:** CR 603.2 / 707.10 (cast trigger of a spell copying itself), CR 111.10 (SOS Pest token: 1/1 BG Pest with attack-life trigger, distinct from STX death-life Pest).
- **External precedent:**
  - *XMage / Forge:* Cast triggers on spells (`Lumaret's Favor`, storm/replicate/cascade) bind the cast spell as the triggering object so copying uses `CopyTriggeringObject` / stack LKI.
- **Single owner & managym choice:**
  1. In `Game::cast_triggers` (`managym/src/flow/triggers.rs:2225`), set `pending.context = Some(Target::StackSpell(object))` on `PendingTrigger` for `TriggerCondition::YouCastThis` whenever the trigger rule reads `ContextRead::TriggeringObject`, and copy `pending.spent = spell.spent.clone()` from `self.spell_on_stack(object)` (matching `check_triggers_for_event` and Replicate). Unlocks `Lumaret's Favor` without an intervening-if (ruling #53).
  2. Add `token.black_green_pest_attack` in `managym/cards/src/tokens.rs` (`tsos` #8, `scryfall_id: "ba854032-6ad2-4654-990a-64006e7f92fd"`, 1/1 B/G Creature — Pest, `"Whenever this token attacks, you gain 1 life."`).

---

## Slices (Riskiest Primitive First)

### Slice 1 — Converge PaymentReceipt Propagation + All 9 Converge Cards
- **Engine edits:**
  - `managym/src/flow/proposed_event.rs`: copy `spent` into `ZoneEntry::replacement_frame`; apply `SpellEntry.extra_entry_counters` in `ZoneEntry::from_spell`.
  - `managym/state/src/stack_object.rs`, `managym/state/src/permanent.rs`, `managym/src/flow/interchangeable.rs`, `managym/src/flow/play.rs`, `targeting.rs`, `resolution.rs`, `retarget.rs`: add boxed `extra_entry_counters: Option<Box<Counters>>` on `SpellOnStack` / `SpellEntry` (not copied by `CopySpell`), `ObjectProperty::ColorsSpent`, `Effect::AddSpellEntryCounters`, and thread `spent: Option<&PaymentReceipt>` into `TargetContext` -> `targets_for_characteristics` / `target_fits_clause` -> `target_clause_filter`.
  - `managym/state/src/ability.rs`, `managym/src/flow/resolution.rs`, ~14 card call sites: generalize `Effect::Discard.count` from `usize` to `EffectValue` (`skip_serializing_if = "EffectValue::is_fixed_one"`, wire `Effect::amount_value`), and accept `impl Into<EffectValue>` in `Effect::exile_top_to_play`.
  - Vocabulary/observability updates: `managym/src/agent/ability_description.rs`, `managym/src/agent/record_vocabulary.rs`, `managym/cards/tests/cards/observability.rs`.
- **Cards (`managym/cards/src/sos.rs`, 9 cards):** `Rancorous Archaic`, `Magmablood Archaic`, `Wildgrowth Archaic`, `Sundering Archaic`, `Arcane Omens`, `Archaic's Agony`, `Snarl Song`, `Together as One` (two `Effect::TargetClause` clauses: `PlayerSelector::TargetClause(0)` + `ObjectSelector::ClauseTarget(1)`), `Transcendent Archaic` (`Effect::choose_one` resolution-time optional draw gating `Discard(You, 2.into())` on `CardsDrawnThisWay >= 1`).
- **XMage/Forge scenarios reproduced:** `SunderingArchaicTest` (`test_Exile`, `test_TooCostlyForExile`), plus all Converge rulings (colorless ≠ color, max 5, free cast = 0, copy = 0, twobrid `{2/R}`/`{2/G}` color payment, excess damage with deathtouch / marked damage, `Transcendent Archaic` optional draw -> discard only if drew ≥ 1).
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test sos --test observability)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests --test-threads 2 -- converge)`

### Slice 2 — Batch ETB (`EnterBatch`), `TurnStep::SecondMain`, Departed Graveyard Target LKI, SOS Pest Token + Remaining 8 Prepared Cards (Closes 36/36 Prepared)
- **Engine edits:**
  - `managym/state/src/ability.rs`: `TriggerCondition::EntersTheBattlefield { subject, #[serde(default, skip_serializing_if = "Per::is_object")] per: Per }`; append `TurnStep::SecondMain`.
  - `managym/src/flow/event.rs`, `proposed_event.rs`, `triggers.rs`: add `GameEvent::EnterBatch` / `EventKind::EnterBatch` (respecting `SuppressEntersTriggers`); map `StepKind::PostcombatMain => Some(TurnStep::SecondMain)`.
  - `managym/src/flow/resolution.rs`: departed `Target::GraveyardCard` non-panicking fallback to `self.state.objects.retained_base(object)` in `target_property`.
  - `managym/cards/src/tokens.rs`: add `token.black_green_pest_attack` (`tsos` #8 `ba854032-6ad2-4654-990a-64006e7f92fd`).
  - Vocabulary/observability updates: `ability_description.rs`, `record_vocabulary.rs`, `observability.rs`.
- **Cards (`managym/cards/src/sos.rs`, 8 cards):** `Spiritcall Enthusiast // Scrollboost`, `Scheming Silvertongue // Sign in Blood`, `Grave Researcher // Reanimate`, `Lluwen, Exchange Student // Pest Friend`, `Emeritus of Ideation // Ancestral Recall`, `Emeritus of Woe // Demonic Tutor`, `Kirol, History Buff // Pack a Punch`, `Leech Collector // Bloodletting`.
- **XMage/Forge scenarios reproduced:** `SimultaneousEntryTriggerTest` (multi-token batch triggers once, `PrepareTest` blink/control-transfer/ability-loss/already-prepared no-op), `Reanimate` Clone-copy MV vs graveyard MV + life loss timing before ETB triggers.
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test sos --test observability)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests --test-threads 2 -- enter_batch)`

### Slice 3 — `Effect::MoveCounters` & `Condition::PutCounterOnSourceThisTurn` + All 9 Increment Cards
- **Engine edits:**
  - `managym/state/src/ability.rs`: append `Effect::MoveCounters { from, to, kind, count }` and `Condition::PutCounterOnSourceThisTurn { kind: Option<CounterKind> }`.
  - `managym/src/flow/turn.rs`, `proposed_event.rs`, `statics.rs`, `resolution.rs`, `interchangeable.rs`, `managym/src/state/hash.rs`: generalize `lore_counters_put_this_turn` -> `counters_put_this_turn: Vec<(ObjectId, PlayerId, CounterKind)>` (retaining `put_lore_counter_on` and `Condition::PutLoreCounterOnSourceThisTurn` untouched); implement `Effect::MoveCounters` (CR 122.5, 609.3).
  - Deleted/renamed internal symbol: `TurnState.lore_counters_put_this_turn` replaced by `TurnState.counters_put_this_turn` (updating `turn.rs`, `proposed_event.rs`, `state/hash.rs`, `interchangeable.rs`, `observability.rs`).
  - Vocabulary/observability updates: `ability_description.rs`, `record_vocabulary.rs`, `observability.rs`.
- **Cards (`managym/cards/src/sos.rs`, 9 cards):** `Tester of the Tangential`, `Fractal Tender`, `Ambitious Augmenter`, `Berta, Wise Extrapolator` (resolving triggered `Effect::mana_choice` per CR 608.2d), `Pensive Professor`, `Cuboid Colony`, `Hungry Graffalon`, `Textbook Tabulator`, `Topiary Lecturer`.
- **XMage/Forge scenarios reproduced:** `AmbitiousAugmenterTest` (`test_Simple`, `test_Condition`, `test_MultiCounters`, `test_MultiTokens` with token multiplier), Increment P/T-swap mid-stack, Increment noncreature guard (CR 702.192), `CountersMoveEffect` clamping + `Doubling Season` interaction + reflexive trigger targeting.
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test sos --test observability)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests --test-threads 2 -- move_counters)`

### Slice 4 — `YouCastThis` Context + All 10 Opus Cards & All 12 Infusion Cards (22 Cards)
- **Engine edits:**
  - `managym/src/flow/triggers.rs` (`cast_triggers`): bind `trigger.context = Some(Target::StackSpell(object))` for `TriggerCondition::YouCastThis` when the rule reads `ContextRead::TriggeringObject`.
- **Cards (`managym/cards/src/sos.rs`, 22 cards):**
  - *Opus (10):* `Colorstorm Stallion`, `Deluge Virtuoso`, `Elemental Mascot`, `Exhibition Tidecaller`, `Expressive Firedancer`, `Molten-Core Maestro`, `Muse Seeker`, `Spectacular Skywhale`, `Tackle Artist`, `Thunderdrum Soloist`.
  - *Infusion (12):* `Efflorescence`, `Follow the Lumarets` (`If(GainedLifeThisTurn)` branching `look_at_top` `0..=2` vs `0..=1` with reveal + hand + `BottomRandom`), `Foolish Fate` (`PlayerSelector::TargetController` LKI after `Destroy`), `Lumaret's Favor`, `Moseo, Vein's New Dean`, `Old-Growth Educator`, `Poisoner's Apprentice`, `Tenured Concocter`, `Thornfist Striker`, `Tragedy Feaster`, `Ulna Alley Shopkeep`, `Withering Curse`.
- **XMage/Forge scenarios reproduced:** `ExhibitionTidecallerTest` (`testBig`, `testSmall`), `MoseoVeinsNewDeanTest` (`test_NoTrigger`, `test_Gain5_NoValidTarget`, `test_Gain5_ValidTarget`), Opus with countered triggering spell + cost reduction + `Molten-Core Maestro` stack mana ability, Infusion static cache invalidation on life gain (`Tenured Concocter`, `Thornfist Striker`, `Ulna Alley Shopkeep`), non-intervening-if Infusion triggers (`Lumaret's Favor`, `Old-Growth Educator`, `Poisoner's Apprentice`, `Tragedy Feaster`) vs intervening-if (`Moseo`), `Colorstorm Stallion` copy ignoring temporary +1/+1 pump.
- **Focused checks:**
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test sos)`

### Slice 5 — All 12 Repartee Cards + Rulings Ledgers, Metadata, Fixtures & Handoff Closure
- **Cards (`managym/cards/src/sos.rs`, 12 cards):** `Conciliator's Duelist`, `Forum Necroscribe`, `Graduation Day`, `Informed Inkwright`, `Inkling Mascot`, `Inkshape Demonstrator`, `Lecturing Scornmage`, `Melancholic Poet`, `Rehearsed Debater`, `Scolding Administrator`, `Snooping Page`, `Stirring Hopesinger`.
- **Non-trivial scenarios reproduced:** Repartee triggers once even when a spell targets two creatures; triggers and resolves even if targeted creature leaves or spell is countered before resolution (rulings #1–#2); stack copies do not trigger Repartee; `Scolding Administrator` dies with both `+1/+1` and `-1/-1` counters (LKI transfers both kinds, rulings #61–#65); `Conciliator's Duelist` delayed end-step return unattaches Equipment and sends Auras to graveyard (ruling #41).
- **Catalog, rulings, and review ledger updates:**
  - Append all 60 cards' Scryfall JSON objects to `managym/tests/fixtures/scryfall_cards.json` (append-only text!).
  - Remove the 60 admitted cards' rows from `.lf/wave/coverage/review.jsonl`.
  - Rebuild and atomically install native extension (`managym/AGENTS.md#rust-commands-and-bindings`), refresh printings (`uv run --no-sync python scripts/cards/refresh_printings.py .cache/scryfall/default-cards.jsonl.gz`), run `managym/cards/tests/cards/check_scryfall.py --bulk .cache/scryfall/default-cards.jsonl.gz --set sos --set token`, refresh Academy fixtures (`uv run --extra dev python scripts/refresh_academy_fixtures.py`), and re-record canonical conformance receipts in place (`./scripts/record-conformance`).
  - **Oracle rulings ledger:** Run `uv run --no-project python scripts/rulings_census.py --set sos --rulings .cache/scryfall/rulings.jsonl.gz --dump-missing`. Classify all missing rulings for the 60 new cards AND the 40 already-admitted SOS cards (all 71 unique ruling texts across the 60 new cards + shared Prepared/reprint rulings) in `managym/tests/fixtures/oracle_rulings.jsonl` and `oracle_rulings_none.txt`, then pin `("sos", "Secrets of Strixhaven", <verified_count>)` in `CLOSED_SETS` in `managym/tests/rules/oracle_rulings_ledger.rs`.
  - **Release-note mechanic rulings ledger:** Fetch official SOS release notes (`https://magic.wizards.com/en/news/feature/secrets-of-strixhaven-release-notes`), add `sos` entries to `managym/tests/fixtures/mechanic_rulings.jsonl` and `SETS` in `managym/tests/rules/mechanic_rulings_ledger.rs`: all `prepare`, `converge`, `increment`, `opus`, `repartee`, `infusion` rulings `tested` (or `out-of-scope`), and `paradigm` rulings `needs: ["paradigm"]` until SOS 4.
  - **Judge Q&A census:** Run `uv run --no-project python scripts/judge_qa_census.py check` (verify zero stale `needs`).
  - **Collation status:** Check `scripts/cards/refresh_collation.py --set sos` (if MTGJSON v5 has `SOS.json.gz`, generate informational `managym/cards/src/collation/sos.json`; do **not** add `sos` to `CLOSED_LIMITED_SETS` or `CLOSED_COLLATIONS` until the final SOS closure batch reaches 0 missing cards).
- **Card-batch handoff checks (final slice, all must pass and be recorded with commit hash in this file):**
  - `uv run --no-project python scripts/card_tests.py`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)')`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test sos --test catalog)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test catalog scryfall::)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test conformance_tests)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests oracle_rulings)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings -- --nocapture)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib state_edit)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo check -p managym --features python)`
  - `uv run --no-project python scripts/rulings_census.py --set sos --rulings .cache/scryfall/rulings.jsonl.gz`
  - `uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q`
  - `uv run --extra dev pytest tests/model/test_input_scales.py tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py tests/model/test_record_coverage.py -q`
  - `uv run --no-sync python scripts/cards/coverage.py report --set sos`

---

## Stress Shapes (for `card-perf`)

Boards from SOS 1 that can grow copies, triggers, or payment/selection choices:

1. **Exponential token-copy doubling (`Colorstorm Stallion`):** 1–8 `Colorstorm Stallion` permanents on board; cast an instant/sorcery spending ≥ 5 mana in main phase. Growth axis: copies double (`2^k`), multiplying `Ward {1}` statics, `Opus` cast triggers, and layer-board entries per spell.
2. **Deep graveyard selection during resolution (`Emeritus of Ideation // Ancestral Recall`):** 16–20 cards in graveyard; declare `Emeritus of Ideation` as attacker and accept `OptionalPayment(ExileFromGraveyard { count: 8 })`. Growth axis: 8 sequential private/public selection decisions over shrinking graveyard domain (`O(N)` choices per step, depth 8).
3. **High-X reflexive combat trigger (`Tester of the Tangential`):** 10+ untapped lands and 5+ creatures at beginning of combat; `OptionalManaPaymentX` announces `X ∈ 0..=N` followed by reflexive target choice and `MoveCounters`. Growth axis: offer count scales linearly with available mana `N` plus `O(creatures)` target offers.
4. **Wide simultaneous token entry (`Spiritcall Enthusiast // Scrollboost`):** 1–4 `Spiritcall Enthusiast` on board + creating `K = 10..50` tokens in one effect (`Jadzi` / `Snarl Song` + `Doubling Season`). Growth axis: `EnterBatch` must emit 1 batch event and queue `O(enthusiasts)` triggers (not `O(K * enthusiasts)`).
5. **Twobrid + Converge payment combinations (`Magmablood Archaic`, `Wildgrowth Archaic`):** 6+ multi-color lands / mana rocks; cast `{2/R}{2/R}{2/R}` or `{2/G}{2/G}`. Growth axis: each `{2/color}` symbol branches between colored and generic payment, interacting with multi-color spend choices (monitor mana-solver latency under `MTG-783` baseline).
6. **Repeated life-gain history invalidations (`Tenured Concocter`, `Thornfist Striker`, `Ulna Alley Shopkeep`):** 6+ Infusion static permanents on board alongside repeated life-gain triggers (`Moseo` Pests / `Bogwater Lumaret`). Growth axis: each life gain bumps `revisions.history` and rebuilds static layer views that read `TurnHistory { LifeGained }`.

---

## Authoritative Rulings Plan

Baseline census (`uv run --no-project python scripts/rulings_census.py --set sos --rulings .cache/scryfall/rulings.jsonl.gz` at `e0edc033d`): **45** already-admitted SOS cards (including basics and reprints) have **442** rulings (**1** classified, **441** missing) plus **1** missing zero-ruling card (`woe.quick_study`). Adding the 60 SOS 1 cards adds **287** Scryfall Wizards rulings (**~729** total ledger rows across SOS), collapsing across the 60 new cards to **71 unique ruling texts** (audited from `.cache/scryfall/rulings.jsonl.gz` snapshot `2026-12-06`):
- **Shared mechanic rulings (28 unique texts):**
  - *Prepared (15 texts, shared across all 36 Prepared cards):* non-prepare creature cannot prepare; copy exceptions ignore prepare spell; illegal targets still unprepare; stopping being creature / becoming copy / losing abilities keeps prepared spell; creature card in all zones; exile copy lifetime & SBA exemption; prepared not copiable; cast base characteristics only; card naming allows inset name; current controller casts; not an alternative cost; unprepare removes copy; cannot prepare twice (`Emeritus of Ideation` attacks while prepared).
  - *Converge (5 texts, shared across 9 cards):* additional/alternative costs count; cannot overpay or ignore reductions; copies = 0 colors; free casts = 0 colors; max 5, colorless ≠ color.
  - *Increment (5 texts, shared across 9 cards):* trigger checks mana spent vs P/T; resolves before triggering spell / survives counter; rechecks at resolution; stat-swap (power ↔ toughness) still passes; noncreature neither triggers nor resolves.
  - *Repartee (2 texts, shared across 12 cards):* resolves before spell / survives counter; target leaving or stopping being a creature doesn't prevent trigger/resolution.
  - *Opus (1 text, shared across 10 cards):* resolves before spell / survives counter.
- **Card-specific rulings (43 unique texts):**
  - `Ambitious Augmenter` (6) & `Scolding Administrator` (5): `-1/-1` counters included (can kill recipient); lethal `-1/-1` sees both `+1/+1` and `-1/-1` LKI; puts (not moves) all counter kinds; multi-token multiplier puts counters on each token; Ozolith interaction (`needs: ["the-ozolith"]` if card-specific or `tested` via general counter-copy semantics — verify exact wording against ledger convention during `card-implement`).
  - `Archaic's Agony` (2): excess damage with marked damage; excess damage with deathtouch (1 = lethal).
  - `Berta, Wise Extrapolator` (1) & `Molten-Core Maestro` (1): triggered mana-adding abilities are NOT mana abilities (use stack).
  - `Colorstorm Stallion` (3): copy ignores tap/counters/auras/non-copy pump; token keeps Opus; copies current copy values if Stallion became a copy.
  - `Conciliator's Duelist` (1): blinked creature drops Auras/Equipment/counters and returns as new object.
  - `Elemental Mascot` (1): impulse play obeys normal costs and land timing.
  - `Emeritus of Woe` (1), `Fractal Tender` (1), `Moseo` (2), `Scheming Silvertongue` (1): intervening-if timing at step start; X=0 in graveyard MV.
  - `Foolish Fate` (1): illegal target suppresses life loss.
  - `Grave Researcher // Reanimate` (5): ETB triggers after life loss (loss of game skips them); multiplayer leave-game (`out-of-scope: multiplayer`); graveyard MV not battlefield MV; creature already on battlefield during life loss; X=0 in graveyard.
  - `Kirol` (1): batch grave departure triggers once.
  - `Lumaret's Favor` (2): non-intervening-if cast trigger; copy keeps target unless changed.
  - `Magmablood Archaic` (1): cast trigger resolves before spell / survives counter.
  - `Old-Growth Educator` (1), `Poisoner's Apprentice` (1), `Tragedy Feaster` (1): non-intervening-if Infusion triggers always fire and check at resolution.
  - `Tenured Concocter` (2): target trigger resolves before spell / survives counter; targeted twice by same spell triggers once.
  - `Tester of the Tangential` (2): move = remove + put (triggers/replacements apply); reflexive trigger targets after paying X.
  - `Wildgrowth Archaic` (1): `{2/G}` pays `{2}` or `{G}`, and green mana can pay `{2}`.

---

## Handoff Verification Record

*(Populated by `card-implement` on the final slice and updated by any fix or `compress` pass.)*
- Tested commit: _pending_
