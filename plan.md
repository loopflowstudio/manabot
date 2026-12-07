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
  4. Add boxed cold field `#[serde(skip_serializing_if = "Option::is_none")] pub extra_entry_counters: Option<Box<Counters>>` on `SpellOnStack` (`managym/state/src/stack_object.rs`, keeping `SpellOnStack` compact and avoiding bloating persistent `Permanent.spell_entry`; update `managym/src/flow/interchangeable.rs` `walk_spell_on_stack` and `effect_execution.rs` `project_stack_object`). Merge in `ZoneEntry::from_spell` alongside `payment.entry_counters()`, do **not** copy in `prepare_copy`/`retain_departed_spell` (CR 707.10), add `Effect::AddSpellEntryCounters { spell: ObjectSelector, kind: CounterKind, amount: EffectValue }`, and check active `EventKind::SpellCast` triggers in `payment_reads_spent_colors` (`mana.rs`) so dual/multi-color spending choices remain complete when cast watchers read `ObjectProperty::ColorsSpent`. Zero per-ETB overhead and exact `ObjectId` spell identity.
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

### Slice 1 — Converge PaymentReceipt Propagation + All 9 Converge Cards — DONE (`6dcc8f630`, `d30750540`)
- Landed `PaymentReceipt` threading into `ZoneEntry::replacement_frame` and target clause filters, `Effect::Discard.count: EffectValue`, `Effect::exile_top_to_play(impl Into<EffectValue>, ..)`, `ObjectProperty::ColorsSpent`, boxed `SpellOnStack::extra_entry_counters` (kept off persistent `SpellEntry`, omitted on copies per CR 707.10), `Effect::AddSpellEntryCounters`, `SpellCast` watcher color-choice awareness in `payment_reads_spent_colors`, and all 9 Converge cards with directed tests (`sos` 37/37, `observability::every_effect_variant_reaches_the_learning_tokens`, `ability_description` 22/22, `target_authority_tests` 60/60, `record_vocabulary`/`effect_execution` 43/43, `match_state_hash_tests` 12/12). Note for later passes: Fractal tokens use `token.fractal` (`"Fractal Token"`), and `SpellOnStack::extra_entry_counters` is projected via existing `"entry counters"` execution text without bloating `Permanent.spell_entry`.

### Slice 2 — Batch ETB (`EnterBatch`), `TurnStep::SecondMain`, Departed Graveyard Target LKI, SOS Pest Token + Remaining 8 Prepared Cards — DONE (`3b65902e0`, `444417e66`)
- Landed `TriggerCondition::EntersTheBattlefield { subject, per: Per }` (with `#[serde(skip_serializing_if = "Per::is_object")]` and `TriggerCondition::enters` helper across existing cards), `GameEvent::EnterBatch` / `BattlefieldEntry` with per-entrant `SuppressEntersTriggers` filtering and `FromZone`/`WasCreated` wrapper support, `TurnStep::SecondMain` mapped from `StepKind::PostcombatMain`, departed `Target::GraveyardCard` non-panicking `retained_base` fallback in `Game::target_property` (CR 608.2h / 202.3e), `token.black_green_pest_attack` (`tsos` #8), and all 8 remaining Prepared cards (closing 36/36 Prepared) with directed tests (`sos` 45/45, `rules_tests -- enter_batch` 1/1, `ability_description` 23/23, `record_vocabulary` 4/4, `observability` 109/109). Note for later passes: `token.black_green_pest_attack` is ready for Infusion/Repartee Pest creators in Slices 4–5.

### Slice 3 — `Effect::MoveCounters` & `Condition::PutCounterOnSourceThisTurn` + All 9 Increment Cards — DONE (`27bb16c76`, `7fd3d4ecc`)
- Landed `Effect::MoveCounters` (CR 122.5 & 609.3: clamps to available counters, no-op on same/missing permanents, emits removal+placement batch through `ProposedEvent::CounterChange` so replacements and triggers apply), `Condition::PutCounterOnSourceThisTurn { kind: Option<CounterKind> }`, generalized `TurnState.lore_counters_put_this_turn` -> `counters_put_this_turn: Vec<(ObjectId, PlayerId, CounterKind)>` across `turn.rs`/`proposed_event.rs`/`statics.rs`/`layers.rs`/`interchangeable.rs`/`state/hash.rs`/`conformance/differential.rs`/`scene/tests.rs`/`observability.rs` (retaining `put_lore_counter_on` and `Condition::PutLoreCounterOnSourceThisTurn` untouched), and all 9 SOS Increment cards (`Ambitious Augmenter`, `Berta, Wise Extrapolator`, `Cuboid Colony`, `Fractal Tender`, `Hungry Graffalon`, `Pensive Professor`, `Tester of the Tangential`, `Textbook Tabulator`, `Topiary Lecturer` — closing 9/9 Increment) with directed tests (`sos` 51/51, `observability` 109/109, `rules_tests -- move_counters` 1/1, `ability_description` 23/23, `record_vocabulary` 4/4, `differential` 15/15, `brynhildr_scene` 1/1). Note for later passes: `TurnStep::Combat` is beginning of combat, `Hero's Downfall` (`ths.rs`) is unconditional creature destruction in tests, and `OptionalManaPaymentX` prompts `ActionSpaceKind::PayOrNot` (`Action::PayCost`) after `ChooseMode` before `WhenYouDo`.

### Slice 4 — `YouCastThis` Context + All 10 Opus Cards & All 12 Infusion Cards — DONE (`bfc8297db`, `21b6563da`)
- Landed `PendingTrigger.context = Some(Target::StackSpell(object))` (when reading `ContextRead::TriggeringObject`, passed into `check_intervening_if` too) and `PendingTrigger.spent` on `TriggerCondition::YouCastThis` in `managym/src/flow/triggers.rs` (`cast_triggers`, unlocking departed-spell LKI copying via `retain_departed_spell`), plus all 10 SOS Opus cards (`Colorstorm Stallion`, `Deluge Virtuoso`, `Elemental Mascot`, `Exhibition Tidecaller`, `Expressive Firedancer`, `Molten-Core Maestro`, `Muse Seeker`, `Spectacular Skywhale`, `Tackle Artist`, `Thunderdrum Soloist` — closing 10/10 Opus) and all 12 SOS Infusion cards (`Efflorescence`, `Follow the Lumarets`, `Foolish Fate`, `Lumaret's Favor`, `Moseo, Vein's New Dean`, `Old-Growth Educator`, `Poisoner's Apprentice`, `Tenured Concocter`, `Thornfist Striker`, `Tragedy Feaster`, `Ulna Alley Shopkeep`, `Withering Curse` — closing 12/12 Infusion) in `managym/cards/src/sos.rs` with 9 directed test suites in `managym/cards/tests/cards/sos.rs` (`sos` 60/60, `catalog --skip scryfall` 20/20, `ability_description` + `record_vocabulary` 27/27). Note for Slice 5: `Effect::Reveal { what: ObjectSelector::Selected }` updates `players[0].known_hand` for revealed top-of-library selections; `next_retarget` with `may_keep: true` uses `Action::Decline` to keep an unchanged target; `response_priority_setup` funds 4 mana per color (`20WWWWUUUUBBBBRRRRGGGG`) with `ManaPayment::Auto` and `skip_trivial = true`.

### Slice 5a — 12 Repartee cards authored + `repartee_triggers_only_when_spell_targets_a_creature` test — DONE (0881b93d7; `sos` 61/61). Finding: cast triggers surface on stack only after settle, so don't assert stack length. 5b pass 1 (no commit): drafted `scolding_administrator_gives_all_its_counters...` (mirror `ambitious_augmenter_transfers_counters...` kill() helper; Administrator 2x +1/+1 + Trample, Downfall from opp, then choose Gray Ogre) but ogre ended with 0 counters — the up-to-1 target prompt likely isn't offered/answered as drafted (offered_targets check after settle); debug by printing offered_targets/stack after settle. `cargo test -p managym-cards --test sos` rebuild takes ~3m20s, run in background. Remaining for 5b: directed tests for Duelist/Necroscribe/Administrator/Snooping Page/Mascot, then everything below.

### Slice 5b — Rulings Ledgers, Metadata, Fixtures & Handoff Closure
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

### `card-perf` Measurement Record (`0265ef934` vs base `9ed8bab7e`, 2026-12-06, `mini-heart` Apple M1)

**Routing: `optimize`** — All 6 new SOS 1 stress boards scale linearly across `4, 8, 16`, **but** uninstrumented release `bench_search` regresses by **+2.49% retired instructions** and **both `bench_steps` and all 3 `bench_search` behavior digests shifted** due to an unintended interchangeability regression in `managym/src/flow/interchangeable.rs`.

#### 1. SOS 1 Stress Shapes (`bench_states --release --features benchmark --sizes 4,8,16`, recipes added in `managym/examples/bench_states/sos.rs`)

| State | Key Checkpoint / Layer | `N = 4` | `N = 8` | `N = 16` | Scaling Verdict |
|---|---|---:|---:|---:|---|
| `colorstorm-stallion` | `order-triggers` observe (actions=4/8/16) | 0.029 ms | 0.034 ms | 0.053 ms | Linear (1.9x) |
| `colorstorm-stallion` | `doubled` search (2N=8/16/32 Stallions, sims=8) | 0.310 ms | 0.367 ms | 0.559 ms | Linear (1.8x) |
| `emeritus-graveyard-exile` | `exile-first` search (N+8=12/16/24 picks, sims=52/68/100) | 1.037 ms | 1.627 ms | 4.304 ms | Linear in offers |
| `emeritus-graveyard-exile` | `exile-last` step:choice (commits 8-exile + Prepare) | 0.027 ms | 0.038 ms | 0.097 ms | Linear (3.5x) |
| `tester-tangential-x` | `choose-x` search (actions=6/10/18, sims=24/40/72) | 0.452 ms | 1.166 ms | 2.912 ms | Linear per rollout × board |
| `tester-tangential-x` | `reflexive-target` search (actions=4/8/16, sims=16/32/64) | 0.319 ms | 0.765 ms | 1.979 ms | Linear per rollout × board |
| `spiritcall-token-batch` | `resolution` step:resolve (`triggers_found`=4/4/4; `trigger_sources`=24/76/276 vs `hare-apparent` baseline 20/72/272 = exact +4 constant) | 0.041 ms | 0.049 ms | 0.108 ms | `EnterBatch` strictly `O(enthusiasts)` = `O(1)` in `K` (`Hare Apparent` `N*(N+1)` `Enters(This)` scan is pre-existing) |
| `archaic-twobrid-converge` | `priority` actions (2 twobrid Converge spells, `N+2` multicolor sources) | 0.021 ms | 0.017 ms | 0.007 ms | Sublinear / flat |
| `archaic-twobrid-converge` | `post-hybrid` step:activate (`calls`=20/30/46, `states`=16/26/40) | 0.149 ms | 0.220 ms | 0.326 ms | Linear (2.2x) |
| `infusion-life-history` | `later-gain` characteristics (`allocs`=23/44/81, `bytes`=2280/4392/8872) | 0.0025 ms | 0.0062 ms | 0.0156 ms | Linear allocs (3.5x); time follows rules-inherent `O(Strikers × creatures)` anthems |
| `infusion-life-history` | `resolution` / `later-gain` step:resolve (`allocs`=127/231/429 & 91/156/284) | 0.026 / 0.029 ms | 0.032 / 0.028 ms | 0.056 / 0.048 ms | Linear (2.1x / 1.6x) |

#### 2. Uninstrumented Release Comparison (`HEAD 0265ef934` vs branch base `9ed8bab7e`, `/usr/bin/time -l`)

- **`bench_steps` (ABBA interleaved, 512 games):**
  - **Base `9ed8bab7e`**: `113,735` steps, digest `4384023519714133525` (matches `managym/perf/baseline.json`), retired instructions `36,449,476,619` / `36,312,309,174` (mean `36,380,892,897`, `319,874` instr/step), wall `5.18s` / `4.26s`, RSS `44.4 MB`.
  - **HEAD `0265ef934`**: `113,205` steps, digest `16464943322605057948` (**SHIFTED**), retired instructions `36,591,687,226` / `36,467,664,980` (mean `36,529,676,103`, `322,686` instr/step), wall `5.25s` / `4.23s`, RSS `45.9 MB`.
  - **Delta**: `+0.41%` total retired instructions (`+0.88%` per step), **behavior digest mismatch**.
- **`bench_search` (Search-64, seeds 1–3 × 40 decisions):**
  - **Base `9ed8bab7e`**: `22,016` sims (seed 1: `8,512`, digest `5846306511490100383`; seed 2: `6,912`, digest `6849724801651806960`; seed 3: `6,592`, digest `874563612510166907` — all 3 match `baseline.json`), total `104.945s`, worst `2.745s`, **retired instructions `816,016,325,285`**, RSS `44.0 MB`.
  - **HEAD `0265ef934`**: `22,656` sims (**+2.91%**; seed 1: `9,088`, digest `8541653641456673864` — diverges at decision 16; seed 2: `6,976`, digest `8782608787484321694` — diverges at decision 16; seed 3: `6,592`, digest `16663431236021095107` — identical top-level action counts, rollout trajectories shifted, `28.045s -> 30.814s`), total `107.070s` (+2.02%), worst `2.938s` (+7.03%), **retired instructions `836,336,125,369` (+2.49%)**, RSS `45.4 MB`.

#### 3. Root Cause & Targets for `optimize`

1. **Primary regression & digest shift (`managym/src/flow/interchangeable.rs:520`):**
   - `ReferenceCensus::walk_turn_state` previously walked `lore_counters_put_this_turn` (Sagas only, empty in non-Saga games) and called `self.mark_object(saga)`. Generalizing it to `counters_put_this_turn` (every `+1/+1` counter put on any permanent this turn, e.g., `Earth King's Lieutenant`, `Badgermole Cub`, `Suki`) now calls `self.mark_object(object)` on **every** permanent that received a counter this turn, unconditionally marking them **non-interchangeable**!
   - This breaks grouping of identical creatures/tokens/lands that receive counters (widening action spaces in rollouts and top-level decisions: `22,016 -> 22,656` sims, **+2.49% retired instructions** on `bench_search`) and shifts all 4 Engine Budget digests (`bench_steps` + all 3 `bench_search` seeds).
   - **Fix:** Stop calling `self.mark_object(object)` for `counters_put_this_turn` in `ReferenceCensus::walk_turn_state` (just like `attacks_this_turn` on line 490). Instead, compare per-object `counters_put_this_turn` state in `same_permanent_state_cheap` **only when relevant** (i.e., when the permanent or game actually observes `PutCounterOnSourceThisTurn` / `PutLoreCounterOnSourceThisTurn`, or only track/compare for permanents that can query it) — keeping identical counter-bearing permanents grouped and restoring all 4 Engine Budget digests to match `9ed8bab7e` / `baseline.json`!
2. **Secondary per-ETB allocation (`managym/src/flow/proposed_event.rs:1975,2174`):**
   - `entered.push(...)` and the `entries: Vec<BattlefieldEntry>` allocation run on every battlefield entry even when `!self.trigger_index().has(EventKind::EnterBatch)`. Gate `entered` collection behind `self.trigger_index().has(EventKind::EnterBatch)` so ordinary ETBs pay zero allocation overhead.

### `engine-measure` Profile & Optimization Plan (`9bddea40e` vs base `9ed8bab7e`, `card-perf` scoped)

Reuses the `card-perf` baseline above (`9bddea40e` only added `managym/examples/bench_states/sos.rs` on top of `0265ef934`; verified uninstrumented release `bench_steps` reproduces `113,205` steps, digest `16464943322605057948`, `36.82B` instructions retired, RSS `45.8 MB`). All 6 SOS 1 `bench_states` recipes scale linearly across `4, 8, 16` with no superlinear new-card path.

#### Uninstrumented Release CPU Profiles (`sample` 1 ms, `mini-heart` Apple M1, `9bddea40e`)

- **`bench_search` (`10,630` samples, inclusive):** `priority_action_space` **30.6%** (`castable_mana_value` 15.4%), `run_payment_frame` **22.0%**, `advance_event_batch` **18.2%** (`drain_pending_events` **13.8%**), `layer_board` **17.3%** (`evaluate_board` **15.7%**), `resolve_top_of_stack` **12.3%**, `check_triggers_for_event` **2.6%**, `fold_action_space` **2.1%** (`ReferenceCensus` 0.9%), `mi_malloc`/`mi_free` **4.9%**, `Game::clone` **0.4%**, `payment_reads_spent_colors` **0.02%** (`2` samples; `spent_mana_read` is `OnceLock` O(1)), `cast_triggers` **0.0%**.
- **`bench_steps` (`3,075` samples, inclusive):** `Observation::try_new` **32.9%** (`populate_permanents` **10.5%**, `player_data` 8.3%, `drop_in_place<PermanentData>` 1.1%), `priority_action_space` **16.9%**, `run_payment_frame` **14.7%**, `advance_event_batch` **11.9%**, `layer_board` **11.8%** (`evaluate_board` **10.5%**), `resolve_top_of_stack` **8.3%**, `check_triggers_for_event` **1.5%**, `fold_action_space` **1.4%**, `mi_malloc`/`mi_free` **4.3%**, `payment_reads_spent_colors` **0.03%** (`1` sample).

#### Optimization Slices (Branch-Scoped Only)

1. **Opt Slice 1 — Restore counter-bearing permanent interchangeability (`managym/state/src/ability.rs`, `managym/src/flow/turn.rs`, `managym/src/flow/interchangeable.rs`, `managym/tests/interchangeable.rs`) — DONE (`65d692cf4`)**
   - Deleted unconditional `counters_put_this_turn` marking in `ReferenceCensus::walk_turn_state`, added zero-alloc `TurnState::counters_put_entries` and recursive `reads_counters_put_this_turn` checks in `post_census_permanents_equivalent`. Finding: `Fractal Tender` has `StaticAbility::Ward` so `foldable_permanent_view` already rejects it; unit tests cover both non-reader creatures and foldable `PutCounterOnSourceThisTurn` readers (`interchangeable` 28/28, `sos fractal_tender` 1/1, `rules_tests cr_609` 2/2).
   - Uninstrumented release (`/usr/bin/time -l`, `mini-heart` M1): restored exact digests across all 4 Engine Budget benchmarks (`bench_steps` `113,735` steps, digest `4384023519714133525`, `36,538,657,266` instr, RSS `45.5 MB`; `bench_search` `22,016` sims, digests `5846306511490100383` / `6849724801651806960` / `874563612510166907`, `816,356,134,222` instr [`+0.04%` vs `9ed8bab7e`, down from `+2.49%`], RSS `45.5 MB`).

2. **Opt Slice 2 — Zero-cost `EnterBatch` when no watcher exists (`managym/src/flow/proposed_event.rs`, `managym/src/flow/triggers.rs`) — DONE (`3a6033d0e`)**
   - Removed unconditional `entered`/`entries` allocations and `GameEvent::EnterBatch` emission in `advance_event_batch`; moved `EnterBatch` derivation into `drain_pending_events` via `check_enter_batch_triggers(&events)` gated on `indexed_sources(EventKind::EnterBatch)` + delayed `EnterBatch` watchers. Debug tests pass (`sos spiritcall` 1/1, `rules_tests enter_batch` 1/1).
   - Stress scaling (`bench_states --release --features benchmark --sizes 4,8,16 spiritcall-token-batch`): `triggers_found = 4/4/4`, `trigger_sources = 24/76/276` (exact `+4` constant over `hare-apparent`, `0.031 / 0.059 / 0.115 ms`, digest `947216e0ad6f4cb786232796c0d4b61aea61e86265780b946b8026771ee13a23`).
   - Uninstrumented release (`/usr/bin/time -l`, `mini-heart` M1): exact match on all 4 Engine Budget digests; `bench_search` **`814,707,349,451`** retired instructions (**`-0.20%`** vs Opt Slice 1, **`-0.16%`** vs base `9ed8bab7e`, **`-2.59%`** vs pre-opt `0265ef934`, total `84.665s`, worst `2.228s`, RSS `45.2 MB`); `bench_steps` `36,495,248,149` / `36,552,586,578` (mean `36,523,917,364`, **`+0.39%`** vs base `9ed8bab7e`, RSS `46.0 MB`). Both planned slices complete — ready for `engine-performance-review`.

#### Ruled-Out Branch Changes & Watch Items

- **Ruled out (not worth a slice):** `payment_reads_spent_colors` (`mana.rs:4741`, 0.02–0.03% of samples because `spent_mana_read` is an O(1) `OnceLock` table lookup), `cast_triggers` (`triggers.rs:2448`, 0% of samples), `SpellOnStack.extra_entry_counters` (+8B cold boxed option, 0% visible cost).
- **Watch item for `engine-performance-review` (do not optimize speculatively before Slices 1–2 land):** `PermanentData.counters_put_this_turn: Vec<String>` (`observation.rs:1995`) adds +24B to `PermanentData` and allocates a `Vec<String>` + `String` per counter-receiving permanent per step in `bench_steps` (`populate_permanents` is 10.5% of `bench_steps`). Re-check matched-digest `bench_steps` retired instructions vs `9ed8bab7e` after Slices 1–2; only open a Slice 3 if a measurable `bench_steps` regression persists.
- **Pre-existing global hotspots (out of `card-perf` scope):**
  - Filed `64dd9a` under `engine` (`engine-performance`): `layers::evaluate_board` (`15.7%` of `bench_search`, `10.5%` of `bench_steps`) spends hot time in `build_seed` cloning printed `Ability`/`Effect`/`TriggerCondition`/`StaticAbility` vectors and running `CreatureTypes::among` -> `subtype_index` `memcmp` on every layer rebuild (including via `drain_pending_events -> sync_enduring_story -> layer_board`).
  - Existing trackers cover the other top global hotspots: `MTG-783` / `MTG-723` (mana payment search / `priority_action_space` + `run_payment_frame`), `MTG-776` / `MTG-762` (`Observation` / catalog-growth overhead in `bench_steps`).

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
- Tested commit: HEAD of jack-heart/d518ea-sos-1-secrets after "Refresh the Scryfall fixture for the SOS cards" (pass 10)
- Passing: `cargo test -p managym-cards --test sos` (70), `rules_tests oracle_rulings` (sos pinned at 729 rulings, 5 zero-ruling cards listed), `rules_tests mechanic_rulings` (2), `conformance_tests` (5, after `refresh_card_fixture.py --bulk`), `catalog scryfall::` (15), `managym-engine --lib state_edit` (25). `refresh_academy_fixtures.py` run (needs `uv run --no-sync --with fastapi --with uvicorn --with httpx`); fixtures regenerated.
- review.jsonl: 60 admitted SOS rows removed. Coverage report: 100 admitted, 0 admitted_untested.
- Caveat: ledger mapping of shared Prepared hash to `glasswright_casts_only_its_creature_from_hand_and_its_sorcery_from_exile` (pass 9) and Skycoach Waypoint ruling to `glasswright_can_prepare_again_after_losing_abilities` were chosen by name, not bodies; reviewers should confirm.
- Deferred to CI: pytest/Python suites, full `cargo test`, `card-perf`.
- **Final verified commit (`0265ef934`, rebuilt `.so` installed at `dfee64452`):**
  - Rust debug (`CARGO_BUILD_JOBS=2 --test-threads 2`): `sos` **82/82**, `rules_tests oracle_rulings` **1/1** (`sos` pinned at 729), `rules_tests mechanic_rulings` **2/2** (`sos`: `converge` 5/5, `flashback` 6/6, `increment` 5/5, `opus` 1/1, `paradigm` 3 total / 0 tested / 0 ignored / 2 needs / 1 out-of-scope, `prepare` 15/15, `repartee` 2/2), `conformance_tests` **5/5**, `catalog scryfall::` **15/15**, `observability` **111/111** (incl. `every_effect_variant_reaches_the_learning_tokens`), `managym-engine --lib record_vocabulary` ok, `effect_execution` **19/19**, `state_edit` **25/25**, `semantic_conformance_tests` **24/24**, `cargo check -p managym --features python` ok.
  - Python & census: `scripts/rulings_census.py --set sos --rulings .cache/scryfall/rulings.jsonl.gz` (**105 cards, 729 rulings: 726 tested / 0 ignored / 0 needs / 3 out-of-scope / 0 missing / 0 stale**); `scripts/judge_qa_census.py check` (**50 in-scope mined: 45 tested / 3 blocked / 2 out-of-scope, 0 missing, 0 stale**); `scripts/public_api.py check` clean; `scripts/cards/coverage.py report --set sos` (**100/266 admitted, 100 indexed, 100 verified, 0 admitted_untested**); pytest across `tests/env/test_observation_batch_archive.py`, `tests/env/test_named_observation_layout.py`, `tests/infra/test_check_scryfall.py`, `tests/infra/test_card_coverage_audit.py`, `tests/semantic/test_text_observation.py`, `tests/model/{test_input_scales,test_effect_vocabulary,test_admission,test_pinned_pilot,test_record_coverage}.py`, `tests/academy/test_academy_drift_gates.py`, `tests/test_public_api_contract.py` **310 passed**.
  - `academy/ui/src/lib/types.ts` (`PermanentState`) matches `protocol/experience-v1.schema.json` (`LegacyPermanentView`) exactly (programmatic field/required diff empty).
  - Deferred to CI (tooling absent locally): `cargo-nextest` (`scripts/card_tests.py`), `rustfmt`, `academy/ui` Vitest/Playwright (`node_modules` absent in worktree), full workspace `cargo test`, `card-perf`.
5b pass 2 (no commit): re-ran Administrator test with an explicit ChooseTarget loop; ogre still 0 counters and the 'Gray Ogre offered' assertion never fired, so the death trigger never presents a target prompt (trigger not firing on LKI counters, or up_to target auto-skipped). Debug next: dump stack_objects + action_space after Downfall resolves; check intervening_if TriggeringHadCounters with change_counters-injected counters.
5b pass 3 (committed): Administrator test passes. Prompt was always offered (ChooseTarget + Decline after Downfall resolves; needs two pass_priority then choose_target) — pass 2 failure was test sequencing, not the card. Remaining: directed tests for Duelist, Necroscribe, Snooping Page, Mascot; Slice 5b ledgers + handoff checks.
5b pass 4 (committed): Inkling Mascot test passes (build now ~2s incremental). Remaining: Duelist, Necroscribe, Snooping Page tests; ledgers; handoff checks; final full sos run.
5b pass 5 (committed): Necroscribe, Snooping Page, Duelist tests pass; full `cargo test -p managym-cards --test sos` = 66 passed. `scripts/rulings_census.py --set sos`: 45 cards in scope (33 with 442 rulings, 12 none); ledger has 3 tested rows; **439 rulings unclassified**. Remaining: classify them (find ledger file via managym/README.md#oracle-rulings-ledger; many rulings repeat across cards, e.g. the Prepared set), add Rust witnesses for testable ones, prune `.lf/wave/coverage/review.jsonl` rows for admitted+tested cards, then `scripts/refresh_academy_fixtures.py` and handoff checks; final full sos run already green.

## Pass 6 note
Ledger: added 315 SOS rows (11 shared Prepared rulings x28 cards + 7 Cryomancer-style singletons) reusing existing FRA/TLA/SOS witnesses; committed. Remaining unclassified: 4 Prepared hashes (3e8408ae4785, a75a6b6c41b0, b24e3972a169, d83c6281e4f7; x28) and 12 singleton rulings (Abigale, Tomekeeper, Emeritus of Abundance/Conflict, Harmonized Trio, Joined Researchers, Pigment Wrangler x2, Skycoach Conductor/Waypoint) need Rust witnesses in sos.rs.
BLOCKER: `rules::oracle_rulings_ledger` fails at oracle_ids.tsv:1433 (catalog has SOS cards missing from tsv). `refresh_printings.py .cache/scryfall/default-cards.jsonl.gz` against the stale installed extension DELETES rows (reverted) -- rebuild the extension first (managym/AGENTS.md maturin release wheel, sequential), then refresh, then run the guard. Not done yet: review.jsonl row removal, refresh_academy_fixtures, handoff verification record.

## Pass 8
Fixed Topiary Lecturer Scryfall ID typo (`baf801e4b`), installed rebuilt .so, refreshed printings additively (`6f2d9d81c`, 81 inserted rows, 0 deleted), `rules_tests oracle_rulings` passes. Next: steps 4-8 (124 missing ruling witnesses in managym/cards/tests/cards/sos.rs: shared Prepared hashes 3e8408ae4785, a75a6b6c41b0, b24e3972a169, d83c6281e4f7 + 12 single-card; remove review.jsonl rows; refresh_academy_fixtures; handoff record; `cargo test -p managym-cards --test sos`).

## Pass 9
Pass 8's "124 missing" was stale: scope is 105 SOS cards / 729 rulings. Copied 90 classifications for already-ledgered hashes (commit "Classify SOS rulings that existing witnesses..."), added witnesses `prepare_copy_is_made_from_the_prepare_spell_not_the_modified_creature` and `preparation_card_is_a_creature_card_in_every_zone` and mapped the 4 shared Prepared hashes (144 rows). Census now: 552 tested, **177 missing rulings (~64 unique hashes)**, 5 zero-ruling cards (sos.efflorescence, follow_the_lumarets, thornfist_striker, ulna_alley_shopkeep, withering_curse -> add to oracle_rulings_none.txt after confirming). Dump the rest with `rulings_census.py --set sos --rulings .cache/scryfall/rulings.jsonl.gz --dump-missing`. Many map to existing tests (increment_rules_thresholds_swap_buff_countered_and_noncreature, converge tests, opus_*, repartee_*, ambitious_augmenter_transfers_counters_including_minus_and_token_multiplier, scolding_administrator_*, infusion_*); read test bodies before mapping. Then: pin CLOSED_SETS (`sos`), prune review.jsonl, refresh_academy_fixtures, handoff record.

## Pass 10
Classified remaining 177 rulings (64 hashes; 3 out-of-scope: Ozolith x2, player leaving), added witnesses `striking_palette_copies_the_next_spell_without_targets` and `repartee_graduation_day_inkwright_and_debater_respond_to_a_creature_targeting_spell`, pinned `sos` in CLOSED_SETS, pruned review.jsonl, refreshed Academy + Scryfall fixtures, handoff record filled. Slice complete.

---

## Review targets

*(Updated by `card-review` pass 4 / decision pass 2 at `0265ef934` — all Pass 3 targets met, 0 blockers remaining, ready to advance.)*

- [x] **1. Protocol v1 TypeScript contract (`academy/ui/src/lib/types.ts`):** Met (`dfee64452`) — `PermanentState` now includes `counters_put_this_turn?: string[];`, matching `LegacyPermanentView` in `protocol/experience-v1.schema.json` with zero field/required drift.
- [x] **2. `origin/main` v11 archive decoding (`archive.rs` + schema pin):** Met (`dfee64452`) — `earlier_archive_layout` resets `fact::KIND` category size to `FactKind::CombatDamageSource as u16` and returns `Ok(layout)` on `origin/main` schema match before truncating `flipped_coin`/`mana_remaining`; `test_observation_batch_archive.py` pins `pre-counter-put-facts` (`7c65ddb043154e3c2dae530cabfb9c6e4cdd1e39578d4df46a6b0ce4fa249cd1`); rebuilt `.so` installed and 310 Python handoff tests pass.
- [x] **3. Remaining 4 Oracle & mechanic ruling witness misalignments:** Met (`0265ef934`) — `mechanic_rulings.jsonl` (`prepare` n=1/n=13, `repartee` n=1/n=2), `sos.emeritus_of_conflict` (`44d9869c9882`, `84452f753f31`), `sos.scolding_administrator` (`3133174d36e3`, `924f2432cd88` with `CounterKind::Fire`), and `sos.repartee` (`4d30988a8221`, countered spell + target dies before trigger resolves) all have direct passing witnesses in `managym/cards/tests/cards/sos.rs` (82/82) and pass both ledger guards and `rulings_census.py --set sos`.

## Deferred findings

- **`missing_booster_index: sos-soa` (7 reprints in `coverage.py report --set sos`):** Pre-existing uncollated Mystical Archive sheet metadata (`fdn.bulk_up`, `hou.abrade`, `lea.giant_growth`, `ody.zombify`, `tla.shared_roots`, `zen.burst_lightning`, `znr.feed_the_swarm`); belongs to SOS Limited collation closure once MTGJSON v5 ships `SOS.json.gz`.
- **`Conciliator's Duelist` 0-target delayed trigger (`sos.rs:3097-3101`):** Choosing 0 targets on `up_to(1, ...)` registers a no-op end-step delayed trigger with empty `remembered` (matches existing `fdn.rs`/`hob.rs` cards; minor cross-set cleanup).
- **Departed graveyard-card CDA power (`managym/src/flow/resolution.rs:898`):** `retained_base` fallback uses `printed.power.unwrap_or(0)` rather than contextual CDA power; irrelevant for `Reanimate` (`ManaValue`), note only for future cards reading power of departed `*/*` graveyard targets.
- **`Effect::MoveCounters` vs. counter-prohibition statics (CR 122.5):** Managym currently models `ModifyCounters` replacements (where replacing placed count to 0 still removes counters per CR 122.5) and has no `Solemnity`-style prohibition static yet; add the check if a counter-prohibition static is introduced later.

## Pass 3 (blockers 1 and 3 done)
- Archive fallback strips CounterPutThisTurn; `counters_put_this_turn` added to .pyi, public_api.json, text-observation field table; mechanic ledger fixed (increment power-or-toughness, prepare n=12 tested). cargo check --features python and mechanic_rulings 2/2 pass.
- Remaining: (2) record-conformance + semantic_conformance_tests; (4) six Oracle/mechanic witness gaps (sos.rs, oracle_rulings.jsonl); (5) .so rebuild/install, judge_qa_census, Academy fixtures, handoff checks, Handoff Verification Record. Also prepare n=1/n=13 witness alignment.

## Pass 4
Target 2 done (conformance re-recorded, 24/24, committed). Remaining: target 4 (six witness gaps in sos.rs + ledgers), target 5 (.so rebuild, judge_qa_census, handoff checks, record).

## Pass 5
Target 4 partial: skycoach_waypoint witness added + ledger remapped (oracle_rulings 1/1 passes). Remaining target 4: repartee (4 behaviors), scolding_administrator (mixed/LKI counters), conciliator_s_duelist (aura/equipment/counters), converge (free/reduced/tax), abigale/emeritus_of_conflict/abundance. Then target 5.

## Pass 6
Target 4 partial: repartee (ordering/target-leaves/two targets/stack copy) and scolding_administrator mixed-counter LKI witnesses added; oracle_rulings + mechanic_rulings remapped and pass. Pass 7: conciliators_duelist_exile_resets_attachments_counters_and_identity added, 08cb2aae9576 remapped. Remaining target 4: converge (`1519ae085925`,`8da39b548b02`,`f83828396d0e`; free/reduced/tax), abigale/emeritus_of_conflict/abundance. Then target 5.

## Pass 8
Target 4 done: converge taxed/reduced/free witness (3d22bd837) and Abigale/Conflict countered-spell + Abundance eight-land recheck witnesses; ledgers remapped, oracle_rulings/mechanic_rulings pass, sos 79/79. Remaining: target 5 only (rebuild/install .so, judge_qa_census, handoff checks, Handoff Verification Record).
