# TRK Limited Closure Plan (Task `6ed387`)

Close Star Trek (`trk`) Limited by authoring the remaining 25 `trk-sds` (Stardates bonus-sheet) cards across their first-printing set files, generating and 17Lands-validating `managym/cards/src/collation/trk.json`, closing Oracle rulings & judge Q&A ledgers, and checking/freezing the 17Lands trophy corpus for closure gates.

## Engine Audit (Real Types vs. Ledger Tags)

Audited all 25 missing cards from `uv run python scripts/cards/coverage.py report --set trk-sds --missing` against `managym/state/src/` and `managym/src/flow/`.

- **18 cards compose directly from existing primitives** (several ledger `shared-machinery` tags already landed on `main`):
  - `ReplacementEffect::ModifyMill { who: Opponent, multiplier: 2, additional: 0 }` (Bruvac)
  - `Effect::Destroy { cant_regenerate: true }` + `EffectValue::Objects { of: Moved }` + `TriggerCondition::YouCycleThis` (Decree of Pain)
  - `AdditionalTriggerEvent::CreatureDies` + Phyrexian mana `{B/P}` + `CounterKind::Indestructible` (Drivnod)
  - `AlternativeCost::Pay { cost: Sacrifice }` + `Modification::LifeTotalCantChange` + `AddKeywords([Hexproof, Indestructible])` (Flare of Fortitude)
  - `EffectValue::Devotion { who: You, colors: [Black, Red] }` + `Modification::RemoveTypes([Creature])` (Mogis; prospective entering-God devotion edge case is tracked in **Task `024b90`** — never shortcut)
  - `ReplacementEffect::ModifyDamage` + `DamageTransform::Add(2)` (Torbran)
  - `TriggerCondition::AnyOf([Casts { cast_from: Some(Exile) }, PlaysLand { played_from: Some(Exile) }])` + `PlayDuration::ThroughYourNextTurn` + `token.treasure` (Prosper)
  - `TriggerCondition::Casts { nth: Some(2) }` + `Effect::CopySpell` + `TurnHistory(You, SpellsCast) >= 3` (Stella Lee)
  - `CardPredicate::any_of([Artifact, Legendary, Saga])` (Jhoira)
  - `EffectValue::Property { of: Each(Other Legendary YouControl), property: Colors, aggregate: Distinct }` + `Effect::SelectObjects { max_mana_value: Some(Arithmetic { op: Sub, left: Property { of: This, property: Power }, right: 1 }) }` — reads live or LKI power (`object_property_or_lki`) and folds the concrete `u8` bound directly into `source.predicate.max_mana_value` for hidden-info resampling (`Asker::SourceNotKept` in `selection_sampling.rs:1751`), needing zero new `SourceRelation` variants (Sisay)
  - `ForPlayer(TargetController)` + `Sacrifice` + `May([search_library])` (Arcum Dagsson)
  - `Effect::GainControl { duration: Indefinite }` (Empress Galina)
  - `Program::Modes` with two target clauses `ClauseTarget(0)` + `ClauseTarget(1)` + `Destroy(AllTargets)` (Hull Breach)
  - `EntersWithCounters(X)` + `RemoveCounterFromSource` (Mikaeus)
  - Tap mana + untap legendary target (Minamo)
  - Mana ability with creature sacrifice cost (Phyrexian Tower)
  - `CounterPresence::Present` + `StaticAbility::Continuous([GrantActivated(AddMana("{G}"))])` (Rishkar)
  - `TriggerCondition::Draws` (Sheoldred)
- **7 cards need 5 small, orthogonal engine mechanisms/fixes** (zero overloaded flags, zero `x` reuse for counts, zero `v11` policy column changes):
  1. **Player activation+cast lock, hand reveal, and opponent-hand guards** → **Sen Triplets** (`arb`)
  2. **Modal spell cast trigger + triggering spell mode count** → **Riku of Many Paths** (`otj`) + new token `token.bird_1_1_u_flying`
  3. **Countered stack-ability target controller LKI** → **Ertai Resurrected** (`dmu`)
  4. **Combat evasion: Fear (`Keyword::Fear`) & Landwalk (`StaticAbility::Landwalk`) + opponent-library `LibrarySearched` event** → **Shizo, Death's Storehouse** (`chk`), **Thada Adel, Acquisitor** (`wwk`)
  5. **Generalized hand-activation reveal while on stack (CR 602.2a) + counter-kind filter on `PutCountersFrom`** → **Talon Gates of Madara** (`m3c`), **Bristly Bill, Spine Sower** (`otj`)

**External Task dependency:**
- **Task `024b90`** ("Devotion ignores the entering God in prospective entry view"): Mogis shares Purphoros's exact devotion static (`ths.purphoros_god_of_the_forge`). Do not duplicate or hack around `024b90`; mark Mogis's prospective entering-God devotion ruling (`[2020-01-24]` replacement-before-entry) as tested with `#[ignore = "024b90: ..."]` if the prospective entry bug affects it, while actively testing all other 13 Mogis rulings.

**17Lands TRK status (checked 2026-12-12):**
- MTGJSON v5 (`5.3.0+20261211`, matching `MTGJSON_VERSION`) has both `TRK.json.gz` (`play` booster with `sourceSetCodes: ["SDS", "TRK"]` and bonus sheet `"stardates"`) and `SDS.json.gz`. No `play-arena` booster → use paper-booster fallback `BOOSTERS["trk"] = ("play", "play")` and validate against 17Lands.
- Draftmancer has `TRKBoosterFactory` (`src/BoosterFactory.ts:5537`).
- 17Lands `draft_data_public.TRK.PremierDraft.csv.gz` is **HTTP 200** (37.4 MB, 2026-11-26) → we **can** validate `trk.json` collation against 10,000 real unopened Arena packs and refresh `tests/fixtures/collation/17lands_p1p1_sample.json`.
- 17Lands `game_data_public.TRK.PremierDraft.csv.gz` is currently **HTTP 404** (`game_data_public.TRK.PickTwoDraft.csv.gz` is HTTP 200, 6.8 MB; `TradDraft` is HTTP 200). Re-check `PremierDraft` at Slice 6; if still 404, close cards + `trk.json` collation + `CLOSED_COLLATIONS` cleanly and leave `CLOSED_LIMITED_SETS` / `limited_pools.py` pending PremierDraft publication (or explicit operator choice to use PickTwoDraft).

---

## Shared Mechanisms

### 1. Player Cast+Activation Lock (`Modification::CantCastOrActivate`) & Hand Reveal (`Modification::HandRevealed`) + Opponent-Hand Guards

- **Engine precedent:**
  - **Phase:** `crates/engine/src/game/casting.rs` (`is_blocked_by_cant_activate_during`, `is_blocked_by_cant_cast_during_for` passing `is_mana_ability` per CR 605.1a); no `RevealHand` continuous modification yet (tracked as AST parser issue `#5240`).
  - **Forge:** `forge-gui/res/cardsfolder/s/sen_triplets.txt` uses four continuous effects on the remembered target opponent (`STCantBeCast`, `STCantBeActivated`, `STHandRevealed`, `STCanPlay` on `AffectedZone$ Hand`). Known Forge bug (#6740): `MayPlay` leaked to the opponent's command zone when zone checks were loose.
  - **XMage:** `Mage.Sets/src/mage/cards/s/SenTriplets.java` (`SenTripletsRuleModifyingEffect` intercepts `CAST_SPELL` + `ACTIVATE_ABILITY` including mana abilities; `SenTripletsOpponentRevealsHandEffect`; `SenTripletsPlayFromOpponentsHandEffect` via `PLAY_FROM_NOT_OWN_HAND_ZONE` strictly checking `Zone.HAND`). Tests in `Mage.Tests/src/test/java/org/mage/test/cards/single/arb/SenTripletsTest.java`: Player A plays Island + casts Lightning Bolt + Darksteel Relic from Player B's hand (Bolt goes to B's graveyard, permanents enter under A's control); Player B cannot tap Taiga for mana or cast Bolt; Player A can still cast normally.
- **CR rule & noun:** CR 101.2 + CR 602.5 + CR 605.3a (player cannot cast spells or activate abilities, including mana abilities); CR 402.3 (player plays with their hand revealed); CR 601.2a / 305.1 (permission to play lands and cast spells from another player's hand).
- **Single owner:**
  - `Modification::CantCastOrActivate` in `managym/state/src/effect.rs` (sibling to `Modification::CantCastOrActivateNonmana`, matching `Restriction::CantActivateAbilities` vs `Restriction::CantActivateNonmanaAbilities` — preserves existing card digests/tokens).
  - `Modification::HandRevealed` in `managym/state/src/effect.rs` (CR 402.3 rule on the affected player; complements `SeesOpponentsHands` on the viewer).
  - Existing `Modification::GrantStatic(StaticAbility::PlayPermission(StaticPlay { from: PlayScope::Zone { zone: Hand, owner: Opponent }, terms: PlayTerms { play_lands: true, .. }, .. }))` on `PlayerSelector::You` with `EffectDuration::EndOfTurn` (already folded into `play_rules[seat].play_permissions` across source departure by `granted_play_statics` in `managym/src/flow/statics.rs:931-940, 1061-1067`, and scanned for priority offers by `action.rs:1247-1269`).
  - Bug fixes in existing code:
    1. `managym/src/flow/statics/board_features.rs` + `managym/src/flow/statics.rs`: add `Modification::HandRevealed => self.mechanics |= BoardFeature::Visibility as u16` to `include_modification`, and record `has_hand_reveal_effect: bool` on `LayerBoard` (from the `self.state.effects` loop at `statics.rs:931`) so `BoardFeature::Visibility::on_board(board)` returns `true` for continuous `HandRevealed` / `SeesOpponentsHands` effects even when `derived.board` is cached.
    2. `managym/src/flow/play.rs` (`permitted_priority_casts:909`, `commit_land_play:1377`, `commit_cast:3700`) and `managym/src/flow/triggers.rs:4423` (`cast_outside_hand`): playing/casting from an opponent's hand (`card.owner != player`) is NOT "from your hand" — guard `zone == Some(ZoneType::Hand) && card.owner == player` for `CastOnlyFromHand`, `plays_outside_hand`, `RecordedCast.outside_hand`, and `TriggerCondition::Casts.cast_outside_hand`.
- **Managym choice:**
  - In `managym/src/flow/mana.rs` (`payment_sources:4622`) and `managym/src/flow/mana/profile.rs`: when `self.player_has(player, &Modification::CantCastOrActivate)` holds, skip adding `fixed_tap_payment` and `activated_abilities` on each permanent while still pushing the `ManaSource` entry for non-mana costs (sacrifice/tap invariants, line 4654), and mark `CantCastOrActivate => self.writes_non_pt = true` (`HandRevealed => {}`) in `mana/profile.rs`. `can_activate_mana_ability` and `activate_mana_ability` inherit this automatically via `payment_model` → `shared_payment_sources` → `payment_sources`.
  - In `managym/src/flow/play.rs`: `nonmana_priority_locked` checks both `CantCastOrActivateNonmana` and `CantCastOrActivate`; `check_activation_terms` (the single CR 602.5 authority called by `activate_ability`, `activate_card_ability_action`, `append_priority_card_abilities`, and `payment_sources`) also rejects `CantCastOrActivate` so hand/graveyard mana abilities are blocked too.
  - In `managym/src/flow/statics.rs`: `reveals_opponent_hand(viewer)` checks `self.player_has(viewer, &SeesOpponentsHands) || self.player_has(self.next_player(viewer), &HandRevealed)`.
  - In `managym/src/flow/action.rs:219-255`: label priority plays from an opponent's hand distinctly (`"from opponent's hand"` when `card.owner != player`).
  - Zero hot-path allocation or `GameState` size increase; exact forks/replays carry effects in `GameState::effects`.
- **Consumer projection:**
  - `Observation` (`managym/src/agent/observation.rs`, `observation_encoder.rs`): add `CantCastOrActivate` and `HandRevealed` to effect modification vocabulary/facts (appended; `v11` frozen columns untouched); opponent hand cards become visible to viewer while `reveals_opponent_hand(viewer)` holds and `known_decklist` retains minima on `refresh_visible_cards()`, stopping at cleanup so future draws stay hidden.
  - `Scene` (`managym/src/scene/`): project both player modifications in `runtime_facts.rs` and `words.rs` / `coverage.rs`.
  - `text_observation` (`managym/src/agent/ability_description.rs`, `manabot/semantic/text_observation.py`): human-readable labels ("can't cast spells or activate abilities", "plays with their hand revealed").
  - `Academy` (`managym/experience.py`, `experience_projection.py`, `record_vocabulary.rs`): both modifications project through existing effect/fact pipeline; opponent hand renders face-up during that turn and reverts at end of turn.
- **Rust fixture scenarios:**
  - Cast instant/artifact and play land from opponent's hand (enters under your control; instant goes to owner's graveyard; respects 1 land/turn and normal sorcery timing and normal mana payment).
  - Locked opponent cannot cast instants, activate battlefield nonmana abilities, activate mana abilities (lands or mana dorks, both at priority and during Ward payment), or cycle cards from hand.
  - Locked opponent's triggered abilities and replacement effects (enters tapped / enters with counters) still function normally.
  - Controller cannot activate abilities (e.g. cycling, Talon Gates of Madara) of cards in opponent's hand.
  - Effects persist if Sen Triplets leaves the battlefield the same turn (CR 611.2a), and expire cleanly at cleanup (visibility reverts so next turn's draw is hidden in viewer observation, while `known_decklist` keeps prior minima).
  - Opponent's hand play does not leak to opponent's graveyard/exile/command zone, and respects `CastOnlyFromHand` (cannot cast from opponent's hand under `CastOnlyFromHand`).

### 2. Modal Spell Cast Trigger (`TriggerCondition::Casts.modal`) & Triggering Spell Mode Count

- **Engine precedent:**
  - **Phase:** `crates/engine/src/game/triggers.rs` carries `modal: Option<ModalChoice>` and `trigger_event: Option<GameEvent>` on pending triggers; `mode_selection` reads event context.
  - **Forge:** `forge-gui/res/cardsfolder/r/riku_of_many_paths.txt` uses `ValidSA$ Spell.Modal` and `SVar:X:TriggeredSpellAbility$NumTimesChoseMode` feeding `DB$ Charm | CharmNum$ X | MinCharmNum$ 0`.
  - **XMage:** `Mage.Sets/src/mage/cards/r/RikuOfManyPaths.java` checks `spell.getSpellAbility().getModes().size() >= 2` and sets `getModes().setMaxModes(spell.getSpellAbility().getModes().getSelectedModes().size())`. Test in `Mage.Tests/src/test/java/org/mage/test/cards/single/otj/RikuOfManyPathsTest.java` casts 2-mode Artful Takedown and picks Riku modes 2 & 3 (+1/+1 counter + trample + 1/1 blue Bird token).
- **CR rule & noun:** CR 700.2a (modal spell: two or more bulleted modes; excludes `WhenKicked::Instead` conditional pairs, includes spree CR 702.172 and `WhenKicked::ChooseAll` modal spells); CR 700.2d (counting total mode selections including repeated picks of the same mode); CR 603.3c (modes chosen as the triggered ability is put on the stack, using the count fixed when the spell was cast).
- **Single owner:**
  - `modal: bool` (`#[serde(default, skip_serializing_if = "std::ops::Not::not")]`) on `TriggerCondition::Casts` in `managym/state/src/ability.rs` (narrow field on the cast trigger, keeping `CardPredicate` unchanged and preserving all existing `Casts` token streams).
  - `EffectValue::TriggeringSpellModes` in `managym/state/src/ability.rs` (dedicated CR 700.2d noun — never overloads `EffectValue::X` or `PendingTrigger.x`!).
  - `PendingTrigger.triggering_amount: i32` (already exists on `PendingTrigger` for event quantities) OR a dedicated `u8` `triggering_modes` field on `PendingTrigger` (zero `GameEvent` widening: read `spell.chosen_modes.len()` from the stack spell when `GameEvent::SpellCast` fires, before it can be countered, keeping `size_of::<GameEvent>() <= 56`). Using a dedicated `u8` field `triggering_modes` on `PendingTrigger` (passed into `EffectFrame::at_announcement`) guarantees zero collision with `triggering_amount` or `x`!
- **Managym choice:**
  - Helper `PrintedCharacteristics::is_modal_spell(&self) -> bool`: `self.spell_modes().is_some_and(|m| m.when_kicked != Some(WhenKicked::Instead))`.
  - When `GameEvent::SpellCast` triggers `TriggerCondition::Casts`, check `modal => spell.is_modal_spell()`, and record `spell.chosen_modes.len() as u8` onto `PendingTrigger.triggering_modes` at trigger collection time (so countering the spell before stack placement or resolution preserves X).
  - Pass `trigger.triggering_modes` into `mode_selection` (`managym/src/flow/modes.rs`) via `EffectFrame::at_announcement` so `Modes { min: 0, up_to: Some(EffectValue::TriggeringSpellModes), .. }` offers 0..=min(X, 3) distinct modes in printed order (`allow_repeat: false`).
  - Also author `token.bird_1_1_u_flying` (`mpr` #4, `26e0e196-36e6-4d7a-a76b-1c2a18270267`) in `managym/cards/data/tokens.json`.
- **Consumer projection:**
  - `Observation` / `record_vocabulary.rs` / `observability.rs`: register `EffectValue::TriggeringSpellModes` and `TriggerCondition::Casts.modal` in catalog/runtime token vocabulary.
  - `Scene` / `text_observation` / `Academy`: describe `modal` cast trigger ("Whenever you cast a modal spell") and `TriggeringSpellModes` ("the number of times you chose a mode for that spell").
- **Rust fixture scenarios:**
  - Cast 1-mode modal spell (e.g. Hull Breach) → Riku allows 0 or 1 mode (exile-and-play through next turn, +1/+1+trample, or 1/1 blue Bird with flying).
  - Cast 2-mode modal spell (e.g. Spree or ChooseTwo) → Riku allows 0, 1, or 2 distinct modes, resolving in printed order; cannot pick same Riku mode twice.
  - Cast repeatable-mode spell (`allow_repeat: true`, choosing same mode 3 times) → X = 3, Riku can choose all 3 modes (ruling `[2024-04-12]`).
  - Cast modal spell with 0 modes chosen (`min: 0`) → Riku triggers with X = 0 (cannot choose any mode; resolves doing nothing).
  - Triggering modal spell countered before Riku's trigger is placed/resolves → X is preserved.
  - Non-modal spell, `WhenKicked::Instead` spell, and copied modal spell (not cast) do NOT trigger Riku.

### 3. Countered Stack-Ability Target Controller LKI (`ResolutionTarget` / `controller_of_target`)

- **Engine precedent:**
  - **Phase / Forge / XMage:** All store the stack object's controller on the stack item and preserve LKI when an ability is countered so subsequent instructions in the same resolution (`"Its controller draws a card"`) still find the ability's controller (CR 608.2h).
- **CR rule & noun:** CR 608.2h (last known information for a targeted object that leaves the stack during earlier instructions of the same resolving spell/ability).
- **Single owner:** `managym/src/flow/decision.rs` (`ResolutionTarget`) and `managym/src/flow/resolution.rs` (`controller_of_target`).
- **Managym choice:**
  - Add `#[serde(skip)] pub ability_controller: Option<PlayerId>` to `ResolutionTarget` (`managym/src/flow/decision.rs:297`), populated once in `resolve_targets` (`resolution.rs:1962`) for `Target::StackAbility(id)` from the stack item before any instruction runs.
  - Have `PlayerSelector::TargetController` read `slot.ability_controller` for `Target::StackAbility(_)` (and keep `controller_of_target` checking live stack items for `Target::StackAbility(id)` so `TriggeringController` also works):
    - `Target::Permanent(id)` → `self.last_known_controller(id)`
    - `Target::StackSpell(object)` → `self.spell_info(object).map(|s| s.controller)`
    - `Target::StackAbility(_)` → `slot.ability_controller` (always exact, whether the ability was countered, couldn't be countered, or is still on the stack!).
  - Compact: `ResolutionTarget` stays `Copy`, adds zero `GameState` hot-table cost, and `#[serde(skip)]` keeps observation tokens and `record_vocabulary.rs` unchanged.
- **Consumer projection:** Internal resolution LKI only (`#[serde(skip)]`). No new observation columns or vocabulary entries.
- **Rust fixture scenarios:**
  - Ertai Resurrected chooses mode 1 targeting opponent's activated ability (e.g. equip/crew/tap) or triggered ability (e.g. prowess/delayed trigger) → ability is countered and its controller draws a card.
  - Ertai targets an uncounterable spell (mode 1) or indestructible creature (mode 2) → counter/destroy fails, target was still legal, so target's controller STILL draws a card.
  - Ertai chooses 0 modes (`min: 0, up_to: Some(1)`) → resolves doing nothing.
  - Ertai cannot target replacement effects (enters tapped / enters with counters / stun counter) or itself in mode 2 ("another").
  - Countering a "next end step" delayed trigger stops it from triggering again next turn (ruling `[2022-09-09]`).

### 4. Combat Evasion: Fear (`Keyword::Fear`) & Landwalk (`StaticAbility::Landwalk`)

- **Engine precedent:**
  - **Phase:** `crates/engine/src/game/combat.rs:4262-4268` (`Keyword::Fear`: blocker must have `CoreType::Artifact` or `ManaColor::Black`), `4308-4313` & `8823-8875` (`Keyword::Landwalk(String)` checking defending player's battlefield lands' subtypes/supertypes).
  - **Forge:** `shizo_deaths_storehouse.txt` (`KW$ Fear`), `thada_adel_acquisitor.txt` (`K:Landwalk:Island`), `CombatUtil.java`.
  - **XMage:** `FearAbility.java` (`blocker.isArtifact(game) || blocker.getColor(game).isBlack()`), `LandwalkAbility.java` (`FilterControlledLandPermanent` checked against `blocker.getControllerId()`).
- **CR rule & noun:** CR 702.36 (Fear: can't be blocked except by artifact creatures and/or black creatures); CR 702.14 (Landwalk: `[type]walk` — can't be blocked as long as defending player controls a land matching the quality).
- **Single owner:**
  - `Keyword::Fear` appended to `for_each_keyword!` in `managym/state/src/card.rs` (fits in existing single `u64` word of `Keywords`; zero struct growth; non-evergreen keyword uses existing fact rows).
  - `StaticAbility::Landwalk(CardPredicate)` in `managym/state/src/card.rs` (orthogonal parameterized evasion static matching `Protection` / `HexproofFrom` / `BlockRestriction`; Islandwalk = `Landwalk(CardPredicate { card_type: Some(Land), subtype: Some("Island") })`, extensible to all landwalk variants with one type).
- **Managym choice:**
  - In `managym/src/flow/combat_actions.rs` (`blocker_can_block_attacker`, line 1082):
    - Fear: if `attacker_view.keywords.has(Keyword::Fear)` and `!(blocker_view.is_artifact() || blocker_view.colors.contains(Color::Black))` → return `false` (uses effective Layer 4 types & Layer 5 colors).
    - Landwalk: in the existing `attacker_view.static_abilities` match (`combat_actions.rs:1110`), match `StaticAbility::Landwalk(predicate)` and return `true` (forbids block) if any phased-in permanent controlled by `self.live_permanent(blocker_id).controller` (defending player per CR 509.1a/702.14c) matches `predicate` on `board` (effective Layer 4 types/subtypes).
  - In `managym/src/flow/resolution.rs:3895`: generalize `self.selection_zone(from, frame) == Some((frame.controller, ZoneType::Library))` to `matches!(self.selection_zone(from, frame), Some((_, ZoneType::Library)))` so searching an opponent's library (Thada Adel, CR 701.19a) also emits `GameEvent::LibrarySearched { player: frame.controller }` (`observation.rs:4047` and `selection_sampling.rs:545, 1761` already handle opponent-library `SelectionDomain::Zone` visibility and sampling).
  - Add `("Fear", def.keywords.has(Keyword::Fear))` and `("Islandwalk", ...)` checks in `managym/tests/conformance_tests.rs`.
- **Consumer projection:**
  - `Observation`: `Keyword::Fear` emits through existing non-evergreen keyword fact rows (no `v11` column widening); `StaticAbility::Landwalk` projects via catalog/static ability tokens and `ability_description.rs`.
  - `Scene`, `text_observation`, `Academy`: add `Fear` keyword label and `Landwalk` static description ("Islandwalk" for basic land subtype, generic "[predicate]walk" otherwise) in `ability_description/static_ability.rs`, `scene/words.rs`, `text_observation.py`, `experience_projection.py`.
- **Rust fixture scenarios:**
  - Fear (Shizo): legendary creature granted fear cannot be blocked by white/green/colorless nonartifact creature; CAN be blocked by black creature, colorless artifact creature, or a green creature painted black / turned into an artifact; nonlegendary creature is not a legal target for Shizo; expires at end of turn; Layer 6 `LoseAllAbilities` removes fear.
  - Islandwalk (Thada Adel): unblockable when defending player controls a basic Island OR nonbasic typed Island (e.g. Steam Vents / Breeding Pool) OR land turned into Island; blockable when defending player controls only a non-Island land that produces `{U}`, or a phased-out Island, or an Island turned into Mountain (Blood Moon), or when *attacking* player controls an Island; Layer 6 `LoseAllAbilities` removes islandwalk.

### 5. Hand-Activation Reveal While on Stack (CR 602.2a / 602.5b) & Single-Kind Counter Doubling (`PutCountersFrom.kind`)

- **Engine precedent:**
  - **Phase:** `crates/engine/src/game/casting.rs` reveals hand source on activation when card remains in hand; counter doubling computes current count of the specified counter type and emits a single `AddCounters` event.
  - **Forge:** `t/talon_gates_of_madara.txt` (`ActivationZone$ Hand | Origin$ Hand | Defined$ Self | Destination$ Battlefield`); `b/bristly_bill_spine_sower.txt` (`AB$ MultiplyCounter | CounterType$ P1P1`).
  - **XMage:** `Mage.Sets/src/mage/cards/t/TalonGatesOfMadara.java` (`SimpleActivatedAbility(Zone.HAND, ...)` checks `controller.getHand().get(source.getSourceId(), game) != null` at resolution); `BristlyBillSpineSower.java` (doubles `+1/+1` counters only).
- **CR rule & noun:** CR 602.2a & CR 602.5b (when activating an ability of a card in a hidden zone, reveal that card until the ability leaves the stack if it remains in that zone after costs are paid); CR 701.10 (double the number of `[kind]` counters on a permanent = put that many counters of that kind on it).
- **Single owner:**
  - `managym/src/flow/play.rs` (card activation stack push, currently gated to `if ability.ninjutsu` at line 4661) + `managym/src/flow/zones.rs` (`reveal_hand_cards`).
  - `#[serde(default, skip_serializing_if = "Option::is_none")] pub kind: Option<CounterKind>` on `Effect::PutCountersFrom` in `managym/state/src/ability.rs` (when `None`, preserves existing "each kind of counter" behavior and tokens identically; when `Some(k)`, reads and puts only kind `k`).
- **Managym choice:**
  - Generalize `play.rs:4661`: whenever an activated ability with `ability.zone == ActivationZone::Hand` is put onto the stack and `self.state.zones.zone_of(object) == Some(ZoneType::Hand)` (i.e. cost payment did not discard/exile it like cycling/channel), call `self.reveal_hand_cards(player, &[object])`. Unifies Ninjutsu, Talon Gates of Madara, and Urban Retreat under one CR 602.2a rule without adding any flag to `ActivatedAbilityDefinition`. Verify `Effect::Move { what: This, to: Battlefield }` does nothing if Talon Gates left hand before resolution (CR 400.7).
  - `PutCountersFrom` with `kind: Some(PlusOnePlusOne)` emits one `EventBatch` of `ProposedEvent::CounterChange` events, so counter replacements (Doubling Season / Hardened Scales) and `PutsCountersOn` triggers interact per CR 701.10 & Bristly Bill ruling `[2024-04-12]`.
- **Consumer projection:**
  - `reveal_hand_cards` already emits `GameEvent::CardRevealed`, updates `known_hand` minima and `known_decklist`, and projects to `Observation`, `Scene`, `text_observation`, and `Academy` history.
  - `PutCountersFrom.kind`: update `ability_description.rs`, `observability.rs`, `record_vocabulary.rs`.
- **Rust fixture scenarios:**
  - Talon Gates: activate `{4}` from hand at instant speed (including opponent's turn / during combat) without consuming a land play → card is revealed in opponent's view (`known_hand` / `CardRevealed` emitted), enters battlefield at resolution, triggers ETB phase-out; discard/move Talon Gates out of hand in response → resolves doing nothing (CR 400.7, ruling `[2024-06-07]`); ETB phase-out with 0 or 1 target creature; phased-out attacker/blocker removed from combat; Aura/Equipment phase out and back in still attached; phased-out permanent ignores statics/triggers/targeting and does not trigger LTB/ETB; counters and entry choices persist on phase-in; `for as long as` continuous effects expire when phased out.
  - Bristly Bill: doubling with `+1/+1` AND non-`+1/+1` (e.g. shield/flying) counters doubles ONLY `+1/+1` counters; interacts with `+1/+1` counter replacement (`ModifyCounters` adds extra); creatures with 0 `+1/+1` counters get 0; landfall triggers on land play AND put-onto-battlefield land, NOT when a permanent becomes a land.

---

## Slices (Riskiest Primitive First)

### Slice 1 — Sen Triplets: Full Activation Lock, Hand Reveal & Opponent-Hand Guards
- **Engine changes:**
  - `managym/state/src/effect.rs`: add `Modification::CantCastOrActivate`, `Modification::HandRevealed`.
  - `managym/src/flow/mana.rs` (`payment_sources`), `managym/src/flow/mana/profile.rs`, `managym/src/flow/play.rs` (`nonmana_priority_locked`, `check_activation_terms`, `permitted_priority_casts`, `commit_land_play`, `commit_cast`), `managym/src/flow/triggers.rs` (`cast_outside_hand`), `managym/src/flow/action.rs` (opponent-hand action label): enforce `CantCastOrActivate` on spells, nonmana abilities, card activations, AND all mana abilities (priority + cost payment); fix `card.owner == player` on `CastOnlyFromHand`, `plays_outside_hand`, `RecordedCast.outside_hand`, and `TriggerCondition::Casts.cast_outside_hand`.
  - `managym/src/flow/statics.rs`, `managym/src/flow/statics/board_features.rs`: wire `HandRevealed` into `reveals_opponent_hand` and `include_modification`, and record `has_hand_reveal_effect` on `LayerBoard` so `BoardFeature::Visibility::on_board` observes player `ContinuousEffect`s even when `derived.board` is cached.
  - Consumer projections: `observation.rs`, `observation_encoder.rs`, `ability_description.rs`, `record_vocabulary.rs`, `scene/`, `manabot/semantic/text_observation.py`, `managym/experience.py` / `experience_projection.py`.
- **Card authored (1):** `arb.sen_triplets` (`managym/cards/data/arb.json`).
- **Tests & root:** `managym/cards/tests/cards/arb.rs` (root `--test a_c`), plus directed rules/observation tests in `rules_tests` and `observability`. Reproduces all `SenTripletsTest` XMage scenarios + all 6 WotC rulings + privacy/expiry/known_decklist checks.
- **Focused checks:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test a_c -E 'test(arb::)'`
  `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)'`

### Slice 2 — Modal Spell Cast Trigger, Mode Count & Stack-Ability Target Controller LKI
- **Engine changes:**
  - `managym/state/src/ability.rs`: `TriggerCondition::Casts.modal: bool`, `EffectValue::TriggeringSpellModes`.
  - `managym/src/flow/trigger.rs`, `managym/src/flow/triggers.rs`, `managym/src/flow/modes.rs`, `managym/src/flow/value.rs`, `managym/src/flow/decision.rs`: detect CR 700.2a modal spells (excluding `WhenKicked::Instead`), capture `chosen_modes.len()` on `PendingTrigger.triggering_modes`, pass through `EffectFrame::at_announcement` into `mode_selection`.
  - `managym/src/flow/decision.rs`, `managym/src/flow/resolution.rs`: add `#[serde(skip)] pub ability_controller: Option<PlayerId>` on `ResolutionTarget` (populated in `resolve_targets`) so `TargetController` succeeds after `Effect::Counter` on `Target::StackAbility` (plus live lookup in `controller_of_target` for `TriggeringController`).
  - Consumer projections: `ability_description.rs`, `record_vocabulary.rs`, `observability.rs`, `scene/`.
- **Cards & tokens authored (2 cards + 1 token):**
  - `token.bird_1_1_u_flying` (`mpr` #4, `managym/cards/data/tokens.json`)
  - `otj.riku_of_many_paths` (`managym/cards/data/otj.json`)
  - `dmu.ertai_resurrected` (`managym/cards/data/dmu.json`)
- **Tests & roots:** `otj.rs` (`--test n_r`), `dmu.rs` (`--test d_g`), plus `observability`. Reproduces `RikuOfManyPathsTest` + repeatable-mode/countered/0-mode/non-modal cases + all 5 Riku rulings + all 4 Ertai rulings (incl. countering activated/triggered/delayed triggers + draw when uncounterable/indestructible).
- **Focused checks:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test n_r --test d_g -E 'test(otj::) | test(dmu::)'`

### Slice 3 — Combat Evasion (Fear & Landwalk), Opponent-Library Search Event & Hand-Activation Reveal
- **Engine changes:**
  - `managym/state/src/card.rs`: `Keyword::Fear`, `StaticAbility::Landwalk(CardPredicate)`.
  - `managym/src/flow/combat_actions.rs` (`blocker_can_block_attacker`): enforce Fear (CR 702.36) and Landwalk (CR 702.14c) using effective Layer 4/5 characteristics.
  - `managym/src/flow/resolution.rs:3895`: emit `GameEvent::LibrarySearched { player: frame.controller }` on opponent-library `SelectObjects` too (CR 701.19a).
  - `managym/src/flow/play.rs:4661`: generalize CR 602.2a reveal-in-hand to any `ActivationZone::Hand` ability whose source remains in hand on stack push.
  - `managym/tests/conformance_tests.rs`: add `Fear` and `Islandwalk` keyword conformance checks.
  - Consumer projections: `ability_description/static_ability.rs`, `observation.rs`, `scene/`, `record_vocabulary.rs`, `observability.rs`, `manabot/semantic/text_observation.py`.
- **Cards authored (3):**
  - `chk.shizo_deaths_storehouse` (`managym/cards/data/chk.json`)
  - `wwk.thada_adel_acquisitor` (`managym/cards/data/wwk.json`)
  - `m3c.talon_gates_of_madara` (`managym/cards/data/m3c.json`)
- **Tests & roots:** `chk.rs` (`--test a_c`), `wwk.rs` (`--test s_z`), `m3c.rs` (`--test m`). Reproduces Fear/Landwalk edge cases (basic vs nonbasic typed Island, Blood Moon, phased-out Island, artifact/black blockers), Thada Adel opponent-library search/shuffle/EOT play (3 rulings), and Talon Gates hand-activation reveal, discard-in-response fizzle, and all 8 phasing rulings.
- **Focused checks:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test a_c --test s_z --test m -E 'test(chk::) | test(wwk::) | test(m3c::)'`

### Slice 4 — Single-Kind Counter Doubling (`PutCountersFrom.kind`)
- **Engine changes:**
  - `managym/state/src/ability.rs` & `managym/src/flow/resolution.rs`: add `kind: Option<CounterKind>` to `Effect::PutCountersFrom`.
  - Consumer projections: `ability_description.rs`, `record_vocabulary.rs`, `observability.rs`, `scene/`.
- **Card authored (1):**
  - `otj.bristly_bill_spine_sower` (`managym/cards/data/otj.json`)
- **Tests & root:** `otj.rs` (`--test n_r`). Covers all 4 Bristly Bill rulings (doubling `+1/+1` only with mixed counters, interaction with counter replacements, landfall on play & put-in, becoming a land doesn't trigger).
- **Focused checks:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test n_r -E 'test(otj::)'`

### Slice 5a — Composing Cards: Replacements, Triggers, Costs & Play Permissions (9 Cards)
Zero engine changes expected (verify any edge cases hit during tests).
- **Cards authored (9):**
  - `jmp.bruvac_the_grandiloquent` (`data/jmp.json`, `tests/cards/jmp.rs`, `--test h_l`) — 3 rulings: double opponent mill, 2 Bruvacs = 4x, ignore non-"mill" GY puts, cap at remaining library.
  - `scg.decree_of_pain` (`data/scg.json`, `tests/cards/scg.rs`, `--test s_z`) — 2 rulings: draw for actually destroyed creatures (incl. tokens, excl. indestructible, overrides regeneration shield); cycling trigger resolves above cycling draw and independently if countered.
  - `one.drivnod_carnage_dominus` (`data/one.json`, `tests/cards/one.rs`, `--test n_r`) — 9 rulings + XMage `DrivnodCarnageDominusTest`: simultaneous death with Drivnod / `Per::Batch` ("one or more creatures die"), LTB triggered by dying, artifact-creature dying triggers artifact-GY triggers, sacrifice triggers NOT doubled, 2 Drivnods = 3x (legend rule), animated land creature dying, independent targets/modes per trigger, `{B/P}{B/P}` life/mana payment + exile 3 creatures for indestructible counter.
  - `mh3.flare_of_fortitude` (`data/mh3.json`, `tests/cards/mh3.rs`, `--test m`) — 8 in-scope rulings (+ 1 Commander-only out-of-scope): nontoken white creature alt-cost (rejects tokens), life total lock (damage triggers fire, lifelink still heals attacker, `SetLifeTotal` & `ExchangeLifeTotals` do nothing, cannot pay >0 life, CAN pay 0 life, life-gain replacements don't apply), hexproof+indestructible locked to resolution board.
  - `dom.jhoira_weatherlight_captain` (`data/dom.json`, `tests/cards/dom.rs`, `--test d_g`) — 2 rulings: artifact/legendary/Saga triggers once even with multiple historic qualities, resolves before/even if spell countered, copies & non-cast entries don't trigger.
  - `bng.mogis_god_of_slaughter` (`data/bng.json`, `tests/cards/bng.rs`, `--test a_c`) — 14 rulings (1 prospective-entry ruling gated on open Task `024b90` if reproduced): B/R devotion counting hybrid once + Phyrexian + ignoring text-box/generic pips, <7 loses Creature+God type & removed from combat (CR 506.4), keeps counters & non-creature abilities, survives `LoseAllAbilities` Layer 4/6 ordering, always creature card/spell off battlefield, upkeep sacrifice-or-2-damage (deals 2 if no creature).
  - `afc.prosper_tome_bound` (`data/afc.json`, `tests/cards/afc.rs`, `--test a_c`) — 2 rulings: end-step exile + play through next turn under normal timing/costs; Pact Boon triggers Treasure on land play OR spell cast from exile (incl. other exile permissions), not on exiling.
  - `otc.stella_lee_wild_card` (NEW `data/otc.json`, NEW `tests/cards/otc.rs`, mount `mod otc;` in `tests/n_r.rs`, `--test n_r`) — 8 rulings: 2nd spell trigger (counts spells before Stella entered) + play through next turn under normal timing/costs; 3+ spells tap activation copies instant/sorcery you control (keeps X, modes, divided damage/counters, additional-cost effects; optional new targets; copy is not cast).
  - `eld.torbran_thane_of_red_fell` (`data/eld.json`, `tests/cards/eld.rs`, `--test d_g`) — 3 rulings + XMage `TorbranThaneOfRedFellTest`: +2 to red sources you control damaging opponent or opponent's permanent (not own permanents, not non-red, not opponent's sources); affected player/controller orders with other modifiers/prevention (0 after prevention -> no +2); divided/trample damage assigned before +2; original source deals the extra damage.
- **Focused checks:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test a_c --test d_g --test h_l --test m --test n_r --test s_z -E 'test(jmp::) | test(scg::) | test(one::) | test(mh3::) | test(dom::) | test(bng::) | test(afc::) | test(otc::) | test(eld::)'`

### Slice 5b — Composing Cards: Targeting, Counters, Dynamic Search & Legendary Lands (9 Cards)
- **Cards authored (9):**
  - `csp.arcum_dagsson` (`data/csp.json`, `tests/cards/csp.rs`, `--test a_c`) — 3 rulings: targets artifact creature (not player), controller sacrifices & optionally searches noncreature artifact onto battlefield & shuffles; fizzles if target illegal; still searches if legal target can't be sacrificed (Sigarda/`CantBeSacrificed`); sacrifice & ETB triggers stack together.
  - `inv.empress_galina` (`data/inv.json`, `tests/cards/inv.rs`, `--test h_l`) — gain control of legendary permanent (incl. land) indefinitely, no untap, ownership unchanged, persists after Galina leaves.
  - `pls.hull_breach` (`data/pls.json`, `tests/cards/pls.rs`, `--test n_r`) — 3 modes; mode 3 chooses artifact + enchantment, same artifact enchantment can fill both slots, partial target illegality still destroys remaining legal target.
  - `v11.mikaeus_the_lunarch` (NEW `data/v11.json`, NEW `tests/cards/v11.rs`, mount `mod v11;` in `tests/s_z.rs`, `--test s_z`) — enters with X `+1/+1` counters; `{T}` adds counter; `{T}`, remove counter puts `+1/+1` on each other friendly creature (still resolves if removing last counter kills Mikaeus to SBA).
  - `chk.minamo_school_at_waters_edge` (`data/chk.json`, `tests/cards/chk.rs`, `--test a_c`) — `{T}: Add {U}`; `{U}, {T}: Untap target legendary permanent` (either player; rejects nonlegendary).
  - `usg.phyrexian_tower` (`data/usg.json`, `tests/cards/usg.rs`, `--test s_z`) — `{T}: Add {C}`; `{T}, Sacrifice a creature: Add {B}{B}` (mana ability requiring creature sacrifice only on second route).
  - `aer.rishkar_peema_renegade` (`data/aer.json`, `tests/cards/aer.rs`, `--test a_c`) — 3 rulings: ETB puts `+1/+1` on up to 2 distinct creatures (can include Rishkar, cannot double-target same creature); grants `{T}: Add {G}` to creatures you control with ANY counter kind, lost when last counter removed.
  - `dmu.sheoldred_the_apocalypse` (`data/dmu.json`, `tests/cards/dmu.rs`, `--test d_g`) — 1 ruling: separate triggers per draw (+2 life for you, -2 life for opponent); simultaneous draws let you order triggers.
  - `mh1.sisay_weatherlight_captain` (`data/mh1.json`, `tests/cards/mh1.rs`, `--test m`) — 2 rulings: +1/+1 per distinct color among OTHER legendary permanents you control (ignores self, colorless, shared colors counted once, noncreature legendaries included); `{W}{U}{B}{R}{G}` searches legendary permanent with `max_mana_value = Arithmetic(Sub, Property(This, Power), 1)` (rejects MV `== power`, allows `{X}` = 0 in library, uses LKI power if Sisay left before resolution, exact hidden-info sampling commitment).
- **Focused checks:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test a_c --test d_g --test h_l --test m --test n_r --test s_z -E 'test(csp::) | test(inv::) | test(pls::) | test(v11::) | test(chk::) | test(usg::) | test(aer::) | test(dmu::) | test(mh1::)'`

### Slice 6 — TRK Collation, Rulings Closure, 17Lands Trophy Check & Card-Batch Handoff Checks
- **Catalog & metadata refresh:**
  - Format catalog JSON: `(cd managym && MANAGYM_CARDS_FORMAT=write cargo test -p managym-cards --test catalog)`.
  - Rebuild native extension atomically: `uv run python scripts/build_managym_extension.py`.
  - Add `"stardates"` to `BONUS_SHEETS` in `scripts/cards/limited_sheets.py` and remove `LimitedSheet("trk", "sds", "Stardates")` from `SHEETS`; delete `.lf/wave/coverage/targets/trk-sds.tsv`.
  - Add `"trk": ("play", "play")` to `BOOSTERS` in `scripts/cards/refresh_collation.py` (with `("trk", "arena", "common"): {"balance_colors": True}` + any 17Lands-evidenced overrides). Run `uv run python scripts/cards/refresh_collation.py --set trk` → writes `managym/cards/src/collation/trk.json`. Register `("trk", include_str!("collation/trk.json"))` in `managym/cards/src/collation.rs`.
  - Rebuild extension again so `collations()` includes `trk`.
  - Refresh targets, printings, and Scryfall fixture:
    - `uv run python scripts/cards/coverage.py refresh --bulk .cache/scryfall/default-cards.jsonl.gz` (generates `.lf/wave/coverage/targets/trk-boosters.tsv`)
    - `uv run python scripts/cards/refresh_printings.py`
    - `uv run python scripts/refresh_card_fixture.py --bulk .cache/scryfall/default-cards.jsonl.gz`
  - Validate collation against 17Lands unopened Arena packs (`draft_data_public.TRK.PremierDraft.csv.gz`):
    - `uv run python -m scripts.cards.validate_collation --refresh --set trk`
    - `uv run python -m scripts.cards.validate_collation --table --set trk` (record table in PR; refine `OVERRIDES` if any metric shows real collation divergence, citing 17Lands counts).
    - Run offline collation guards: `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-cards --test catalog scryfall:: -p managym-engine --lib format::collation)` and `uv run --extra dev python -m pytest tests/infra/test_refresh_collation.py tests/training/test_pack_collation.py -q`.
- **17Lands Trophy Corpus & Closure Gates:**
  - Re-check `https://data.17landscapes.com/analysis_data/game_data/game_data_public.TRK.PremierDraft.csv.gz`.
  - **If HTTP 200:** run `refresh_trophy_corpus.py --set trk` (with `doppler run -p manabot -c prd --` if Doppler available, else `--no-publish` and flag R2 upload handoff), verify `tests/training/test_trophy_corpora.py`, run `uv run python scripts/cards/coverage.py report --set trk --close trk` (exit 0), and add `trk` to `CLOSED_LIMITED_SETS` (`scripts/cards/coverage.py`), `CLOSED_COLLATIONS` (`managym/cards/tests/cards/scryfall.rs`), and `Population` (`manabot/recipes/limited_pools.py`).
  - **If still HTTP 404:** add `"trk"` to `CLOSED_COLLATIONS` in `managym/cards/tests/cards/scryfall.rs` (verifies 100% collation card admission), leave `CLOSED_LIMITED_SETS` and `limited_pools.py` untouched until `game_data_public.TRK.PremierDraft.csv.gz` publishes (or operator approves PickTwoDraft), verify `uv run python scripts/cards/coverage.py report --set trk` shows `0` missing cards in `trk` and `trk-boosters` and only `missing_trophy_corpus: trk` under informational status, and document exact 17Lands URL statuses in the PR.
- **Oracle rulings, mechanic rulings & Judge Q&A:**
  - Run `uv run --no-project python scripts/rulings_census.py --set trk --dump-missing` (and across all 22 touched sets) and wire every one of the 91 WotC rulings across the 25 cards into `managym/tests/fixtures/oracle_rulings/<set>.jsonl` (plus `trk` pin in `CLOSED_SETS` of `managym/tests/rules/oracle_rulings_ledger.rs` if closing `trk`).
  - Run `uv run --no-project python scripts/judge_qa_census.py check` and resolve any missing/stale rows.
  - Check `managym/tests/rules/mechanic_rulings_ledger.rs` for `trk` release notes status.
- **Card-batch handoff checks (final slice):**
  - `uv run --no-project python scripts/card_tests.py`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test conformance_tests)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --lib printings::)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test catalog)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests oracle_rulings)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings -- --nocapture)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests cr_citations)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib state_edit)`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)')`
  - `uv run --extra dev pytest tests/infra/test_check_scryfall.py tests/infra/test_card_coverage_audit.py -q`
  - `uv run --no-project python scripts/rulings_census.py` (whole catalog check for cross-set additions)
  - `uv run --no-project python scripts/judge_qa_census.py check`
  - `uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q`
  - `uv run --extra dev pytest tests/model/test_input_scales.py tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py tests/model/test_record_coverage.py -q`
  - `uv run python scripts/public_api.py check`
  - `(cd managym && CARGO_BUILD_JOBS=2 cargo fmt --all -- --check && CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets --all-features)`

---

## Authoritative Rulings Plan (91 WotC Rulings across 25 Cards)

Every WotC ruling from Scryfall bulk rulings is accounted for below (exact hashes populated by `scripts/rulings_census.py --dump-missing` once printings are refreshed):

| Card (Set) | Rulings | Plan |
|---|---:|---|
| Arcum Dagsson (`csp`) | 3 | All 3 `tested` in `cards::csp` (targets creature not player; fizzles on illegal target, still searches if legal target can't be sacrificed; sacrifice + ETB triggers stack together) |
| Bristly Bill, Spine Sower (`otj`) | 4 | All 4 `tested` in `cards::otj` (doubling puts equal counters & interacts with replacements; landfall on play & put-in; becoming a land doesn't trigger; multiple landfall trigger ordering) |
| Bruvac the Grandiloquent (`jmp`) | 3 | All 3 `tested` in `cards::jmp` (2 Bruvacs = 4x; non-mill GY puts unaffected; look/reveal-then-GY unaffected) |
| Decree of Pain (`scg`) | 2 | All 2 `tested` in `cards::scg` (cycling trigger stacks above cycling draw; countering trigger still resolves cycling draw) |
| Drivnod, Carnage Dominus (`one`) | 9 | All 9 `tested` in `cards::one` (sacrifice not doubled; LTB on dying doubled; own & others' dies doubled; separate targets/modes/payments per instance; simultaneous death with Drivnod; simultaneous death with another leaving observer; 2 Drivnods = 3x incl. legend rule; animated land dying; non-creature-worded GY trigger when artifact creature dies) |
| Ertai Resurrected (`dmu`) | 4 | All 4 `tested` in `cards::dmu` (replacement effects can't be targeted; activated keyword like equip/crew can be targeted; countered "next step" delayed trigger doesn't re-trigger; triggered keyword like prowess can be targeted) |
| Flare of Fortitude (`mh3`) | 9 | 8 `tested` in `cards::mh3` (damage triggers still fire; life-gain/loss replacement replaced with nothing; replacing life-gain can't apply; can't pay >0 life, can choose to be dealt damage; `SetLifeTotal` no-op; `ExchangeLifeTotals` no-op for both players; life-change spells still resolve; doesn't prevent damage / lifelink interaction); 1 `out-of-scope` (Commander damage tracking) |
| Jhoira, Weatherlight Captain (`dom`) | 2 | All 2 `tested` in `cards::dom` (multi-historic counts once; resolves before/even if cast spell is countered) |
| Mogis, God of Slaughter (`bng`) | 14 | 13 active `tested` in `cards::bng` (hybrid/Phyrexian devotion; devotion at resolution; text-box pips ignored; generic pips ignored; 2 damage when no creature to sacrifice; counters persist when noncreature; removed from combat when noncreature; loses Creature+God type; survives `LoseAllAbilities`; abilities work while noncreature; always creature off battlefield; ETB triggers count Mogis's own pips; 2-color hybrid counted once); 1 prospective entering-God replacement ruling (`[2020-01-24]`) tracked under open **Task `024b90`** (`#[ignore = "024b90: ..."]` if still reproducing) |
| Prosper, Tome-Bound (`afc`) | 2 | All 2 `tested` in `cards::afc` (Pact Boon triggers from any exile play; Mystic Arcanum follows normal timing/costs) |
| Riku of Many Paths (`otj`) | 5 | All 5 `tested` in `cards::otj` (modal definition incl. spree; pre-KTK bulleted modal spells; repeated mode choices count toward X; cannot repeat Riku's own modes; normal timing/costs for exiled card) |
| Rishkar, Peema Renegade (`aer`) | 3 | All 3 `tested` in `cards::aer` (any counter kind grants `{T}: Add {G}`; can target self; cannot target same creature twice) |
| Sen Triplets (`arb`) | 6 | All 6 `tested` in `cards::arb` (replacement effects unaffected; activated keywords like cycling blocked; normal land-play limit & spell timing; mana abilities blocked; triggered abilities unaffected; controller can't activate abilities of cards in opponent's hand) |
| Sheoldred, the Apocalypse (`dmu`) | 1 | 1 `tested` in `cards::dmu` (simultaneous draws by both players let controller order triggers) |
| Sisay, Weatherlight Captain (`mh1`) | 2 | All 2 `tested` in `cards::mh1` (LKI power if Sisay left before resolution; `{X}` in library has MV 0) |
| Stella Lee, Wild Card (`otc`) | 8 | All 8 `tested` in `cards::otc` (copy keeps X; copy keeps divided damage/counters & target count; copy keeps modes; spells cast before Stella entered count; optional new legal targets; copy is not cast; copy keeps paid additional costs; exiled card uses normal timing/costs) |
| Talon Gates of Madara (`m3c`) | 8 | All 8 `tested` in `cards::m3c` (phased-out attacker/blocker removed from combat; "for as long as" expires on phase-out; Aura/Equipment phase out & in attached; entry choices remembered; phases in before untap step without sickness & keeps counters; treated as not existing; no LTB/ETB triggers; hand-activation reveal & fizzle if not still in hand) |
| Thada Adel, Acquisitor (`wwk`) | 3 | All 3 `tested` in `cards::wwk` (unplayed card stays exiled after EOT; normal artifact timing/land-limit/mana payment; must search & shuffle even if no artifacts / fail to find) |
| Torbran, Thane of Red Fell (`eld`) | 3 | All 3 `tested` in `cards::eld` (affected player/controller orders with other modifiers & prevention to 0 skips +2; trample/divided damage assigned before +2; original source deals extra damage) |
| Empress Galina, Hull Breach, Mikaeus, Minamo, Phyrexian Tower, Shizo | 0 | No WotC rulings (all behavior covered by directed card tests & `*.none.txt`) |

---

## Stress Shapes (for `card-perf`)

1. **Rishkar, Peema Renegade — Wide Board Mana Enumeration:**
   - **Cards:** Rishkar + 10–20 creatures with counters (`+1/+1` or other kinds) + opponent blockers.
   - **Step:** Main phase priority & mana payment (`collect_mana_sources`, `LayerBoard` Layer 6 `GrantActivated` mana abilities).
   - **Growth axis:** Number of creatures with counters (`N`), stressing Layer 6 mana-ability grants and mana solver source enumeration.
2. **Sen Triplets — Dual-Hand Priority Offer & Visibility Enumeration:**
   - **Cards:** Sen Triplets + opponent with 7–15 cards in hand (mix of lands, instants, sorceries, modal spells, cards with hand-activated abilities) + controller with 7 cards in hand.
   - **Step:** Controller's main phase priority (`priority_actions_for_object`, `play_routes`, `refresh_visible_cards`, observation encoding).
   - **Growth axis:** Opponent hand size (`H_opp`) × playable routes (`PlayScope::Zone { Hand, Opponent }`) + visibility refresh checks on every instruction boundary.
3. **Drivnod, Carnage Dominus + Decree of Pain — Simultaneous Mass-Death Trigger Fan-Out:**
   - **Cards:** Drivnod (1–2 copies via nonlegendary clone) + 10–20 creatures with dies/LTB triggers + Decree of Pain.
   - **Step:** Resolution of Decree of Pain & trigger placement (`process_event_batch`, `additional_trigger_counts`, `TriggerPlacement` ordering).
   - **Growth axis:** Dying creatures (`C`) × watching permanents (`W`) × trigger multiplier (`1 + Drivnods`).
4. **Riku of Many Paths — Multi-Mode Choice Tree:**
   - **Cards:** Riku (1–2) + repeatable/spree modal spells choosing X = 3+ modes.
   - **Step:** Trigger stack placement (`trigger_mode_selection`, `Modes.up_to`) + resolution.
   - **Growth axis:** Triggering mode count (`X`) and sequential mode-choice branches (`C(3, 0..=3)`).
5. **Bristly Bill, Spine Sower — Wide Board Counter Doubling & Landfall:**
   - **Cards:** Bristly Bill + 10–20 creatures with mixed `+1/+1` and non-`+1/+1` counters + counter replacement (`ModifyCounters`) + land-entry batches.
   - **Step:** Activation resolution (`Effect::PutCountersFrom { kind: Some(PlusOnePlusOne) }`, `EventBatch` replacement/trigger fan-out).
   - **Growth axis:** Creatures (`C`) × counter kinds per creature (`K`), verifying `EventBatch` stays linear in `C`.
6. **Sisay, Weatherlight Captain — Layer 7c Color Aggregation + Large-Library Dynamic Search:**
   - **Cards:** Sisay + 10–15 multicolored legendary permanents (with Layer 4/5 type/color modifiers) + 40-card library with mixed legendary permanents.
   - **Step:** Continuous layer evaluation (`ObjectProperty::Colors` + `Aggregate::Distinct` in Layer 7c) and `{W}{U}{B}{R}{G}` search (`SelectObjects` with `max_mana_value = Arithmetic(Sub, Property(This, Power), 1)`).
   - **Growth axis:** Battlefield legendaries (`L`) on every layer rebuild + library size (`D`) at search resolution.
7. **Stella Lee, Wild Card — Repeated Spell Copies on Stack:**
   - **Cards:** Stella Lee + untap engine (e.g. Cerulean Wisps / Minamo) + instant/sorcery spells on stack.
   - **Step:** Priority + `Effect::CopySpell` + target reselection (`ChangeTarget`).
   - **Growth axis:** Stack copy chain depth (`S`) and legal target retargeting choices.

## Pass log
- Pass 1 (Slice 1 partial): added `Modification::CantCastOrActivate`/`HandRevealed` through effect.rs, observation names (100), record_vocabulary, ability_description, mana payment lock, play.rs lock, reveals_opponent_hand, board_features, python text labels; authored `arb.sen_triplets` (validates, `cargo check -p managym-cards --tests` ok). REMAINING in slice 1: opponent-hand guards (`card.owner == player` for CastOnlyFromHand/outside_hand/cast_outside_hand), action label, directed tests in tests/cards/arb.rs + statics rule test array, refresh_card_fixture.py, rulings/printings. Then Slices 2-6.

## Pass 2 log
- Committed: owner guards for hand-play recording/triggers (play.rs, triggers.rs); Sen Triplets JSON `affected` fixed to `{"Players":{"TargetClause":0}}` (plain `"Target"` selects objects); test `sen_triplets_opens_the_opponents_hand_to_its_controller` passes (a_c).
- Remaining Slice 1: action.rs label for plays from opponent hand; add CantCastOrActivate/HandRevealed to statics.rs rule-test array; test lock blocks opponent's own cast; refresh_card_fixture.py; printings/rulings ledgers. Then Slices 2-6.
- Test tip: set_player_mana_pool doesn't republish action space; use real lands.

- Pass 3 (decision): statics rule array covers CantCastOrActivate/HandRevealed. Still open in Slice 1: action label for opponent-hand plays, lock-blocks-opponent test, refresh_card_fixture.py, printings/rulings ledgers.
