# MTG-577 Plan — VOW 1: Day/Night, Werewolves, and Wolves

Batch plan for the 32 cards assigned to MTG-577 (Wave 1 of the Innistrad: Crimson Vow closure, running beside MTG-578 VOW 2). Audited directly against `managym/state/src/`, `managym/src/`, and `managym/cards/src/` using current Scryfall Oracle text (VOW has no set ledger in `.lf/wave/coverage/research/standard-2026-11/sets/` yet).

All 32 cards are buildable inside MTG-577; **0 cards** wait on an authority owned by another Task.

---

## 1. Cohort Audit (32 Cards)

### A. Composes directly from today's native types (10 cards)

| # | Card | Key | Scryfall ID | Notes |
|---|---|---|---|---|
| 1 | Lightning Wolf | `vow.lightning_wolf` | `7211e4c3-e940-41da-88e4-4630eab447a6` | `{1}{R}` sorcery-speed activation granting first strike (`sorcery_timing: true`). |
| 2 | Snarling Wolf | `vow.snarling_wolf` | `ecd271d7-a3c8-4448-b8e2-bcef5d7e9118` | `{1}{G}` pump `+2/+2` (`once_each_turn: true`). |
| 3 | Sporeback Wolf | `vow.sporeback_wolf` | `3fb04879-9348-4d4f-9a23-c82fd99d04c6` | `StaticAbility::continuous(This, Some(Condition::YourTurn), [pump(0, 2)])`. |
| 4 | Runebound Wolf | `vow.runebound_wolf` | `6f9615f0-376f-4ac0-b269-5f497f2b5223` | `{3}{R}, {T}`: `DealDamage` equal to `each_you_control(wolf_or_werewolf()).count()` to `Target(Opponent)`. |
| 5 | Ascendant Packleader | `vow.ascendant_packleader` | `142c5b67-5de9-41da-b57f-7ce771457a3e` | `ReplacementEffect::EntersWithCounters` with `ControlsAtLeast(1, min_mana_value: 4)` + `Casts` trigger (`min_mana_value: 4`). |
| 6 | Flourishing Hunter | `vow.flourishing_hunter` | `2abc54df-773d-4f46-b241-e1f42af8ab95` | ETB `GainLife` of `each_other_you_control(creature()).property(Toughness, Aggregate::Max)`. |
| 7 | Howling Moon | `vow.howling_moon` | `ca50b6a5-2e58-4de3-b0e1-0b33536f69a6` | Beginning-of-combat pump on `PermanentYouControl(wolf_or_werewolf())` + `Casts { who: Opponent, nth: Some(2), .. }` creating `token.wolf_2_2_g`. |
| 8 | Desperate Farmer // Depraved Harvester | `vow.desperate_farmer` | `467c566e-7f6a-40c9-8fd7-da6ae96df56c` | `Dies(another_you_control(creature()))` -> `Effect::TransformSource` (CR 701.27f guard already on `TransformSource`); back `color_override: [Black]`. |
| 9 | Panicked Bystander // Cackling Culprit | `vow.panicked_bystander` | `031c5cff-e579-432a-bcee-864b12eb0558` | `Dies(ThisOr(another_you_control(creature())))` -> `GainLife(1)`; end-step `intervening_if` `Compare(LifeGainedThisTurn(You) >= 3)` -> `TransformSource`; back `color_override: [Black]`, `{1}{B}` deathtouch. |
| 10 | Ulvenwald Oddity // Ulvenwald Behemoth | `vow.ulvenwald_oddity` | `5fdf5fc4-69c8-4a59-9095-c2feefb64371` | `{5}{G}{G}` -> `TransformSource`; back `color_override: [Green]`, static `+1/+1`, trample, haste to `OtherYouControl(creature())`. |

### B. Waiting on a small shared primitive owned by MTG-577 (22 cards)

| Shared primitive | Cards unlocked (count) |
|---|---|
| **Day/Night (CR 730 / 726) + Daybound/Nightbound (CR 702.145)** (`DayNight`, `Keyword::Daybound/Nightbound`, `Condition::DayNight`, `Effect::SetDayNight`, untap turn-based check, entering transformed at night, simultaneous static sync, full observability/Academy/LLM plumbing) | **13 core cards:** Fearful Villager // Fearsome Werewolf (`5eb3a08e-1d31-4ab9-854f-a86b060696ec`), Hookhand Mariner // Riphook Raider (`54a4b031-0919-44aa-a35e-68da7a27235a`), Weary Prisoner // Wrathful Jailbreaker (`e641467b-ac2e-4d29-aed7-5cc227c3b1ce`), Oakshade Stalker // Moonlit Ambusher (`8bcaa944-4e45-457c-be9c-07377b6ed08b`), Weaver of Blossoms // Blossom-Clad Werewolf (`73bf2a0a-b97d-4b90-abd6-d1755734ea15`), Lambholt Raconteur // Lambholt Ravager (`0cbee24c-9147-46cb-a5f9-8d919c021aa4`), Avabruck Caretaker // Hollowhenge Huntmaster (`c0c358b4-5af2-438f-8bd5-beb0ee6b518b`), Child of the Pack // Savage Packmate (`cb168e3c-2c78-4e70-a39b-06aa6a47998c`), Infestation Expert // Infested Werewolf (`0936761c-7cdc-49ef-8a0d-ed79219f1056`), Wolfkin Outcast // Wedding Crasher (`7a743426-6333-4ca6-9207-163b325ba435`), Volatile Arsonist // Dire-Strain Anarchist (`87a02ac1-c43a-43cc-9c2b-628cfdeb4cbf`), Wolf Strike (`02e9cd00-7ffd-44e1-aa0f-c94489ff4a0f`), Into the Night (`b5a96286-0dda-4761-a1c5-241288c36275`) — plus 3 more Daybound cards below that also use Slices 2–3 |
| **Transform trigger (`TriggerCondition::Transforms`) + hand-reveal `Effect::Reveal` / `SelectCards` origin** | **2 cards:** Howlpack Piper // Wildsong Howler (`c7ceaf83-09c0-4492-a75d-4c47bd421858`), Concealing Curtains // Revealing Eye (`612b2e6e-fe8d-49ad-b845-6fa7fa59ffd1`) |
| **Recipient damage trigger (`TriggerCondition::IsDealtDamage`) + `ObjectSelector::DamagedThisWay`** | **2 cards:** Ill-Tempered Loner // Howlpack Avenger (`f3d1e90b-0c99-46da-b4f6-4b7be27dbd5c`), Ballista Watcher // Ballista Wielder (`63d96c52-66ce-4b46-9a0b-7cd9a43f9253`) |
| **Graveyard-exile activation cost (`exile_from_graveyard`) + linked-exile play trigger (`TriggerCondition::PlaysExiledWithThis`)** | **2 cards:** Kessig Wolfrider (`180b1a4f-c071-4742-9c57-9d775be0ed4f`), Voltaic Visionary // Volt-Charged Berserker (`a8b85386-462b-46f8-9412-fd47ed1dc1da`) |
| **Turn-history discard count (`PlayerTurnHistory::cards_discarded` + `EffectValue::CardsDiscardedThisTurn`) + `Condition::ControlsAtLeast { another: true }`** | **3 cards:** Ragged Recluse // Odious Witch (`7fb728de-0d6e-4b32-b0c4-edd7382d1391`), Hungry Ridgewolf (`804e0e1d-9c9c-46e6-8533-88e18a91ceff`), Packsong Pup (`d43d9686-a5e4-413b-8a34-3430788dd1b9`) |

### C. Waiting on an authority owned by another Task (0 cards)

None.

### New Tokens (`managym/cards/src/tokens.rs`)

| Key | Scryfall ID (`tvow`) | Characteristics | Used by |
|---|---|---|---|
| `token.wolf_2_2_g` | `d5f1e139-3054-4273-8a4d-faaaa9c383a8` | 2/2 Green Wolf creature token | Child of the Pack, Howling Moon |
| `token.insect_1_1_g` | `f3ac66f8-4bb2-42bd-9a18-7da9c3839c8b` | 1/1 Green Insect creature token | Infestation Expert // Infested Werewolf |
| `token.wolf_3_2_r` | `001cc57e-f3fc-4790-a9e5-171b2e3e8739` | 3/2 Red Wolf creature token | Kessig Wolfrider |

---

## 2. Shared Primitive Designs (CR Ownership & Wire Shapes)

### P1. Day/Night (CR 730 / VOW CR 726) & Daybound/Nightbound (CR 702.145)

- **State & CR ownership:**
  - `pub enum DayNight { Day, Night }` in `managym_state::ability` (re-exported / imported cleanly; `#[serde(rename_all = "lowercase")]` on wire views, `DayNight::Day` / `DayNight::Night` in learning tokens).
  - `GameState::day_night: Option<DayNight>` (default `None`: neither day nor night, CR 730.1). Never resets at end of turn; once `Some`, only transitions between `Day` and `Night`.
  - `TurnState::previous_turn_active_spells: u32`: captured inside `TurnState::advance_step_position()` from `self.spells_cast[self.active_player.0].len() as u32` right before `self.spells_cast` clears. Counts only spells cast by the previous turn's active player (CR 730.2a–b; copies put directly on stack and land plays do not enter `spells_cast`).
  - `Keyword::Daybound => "daybound"` and `Keyword::Nightbound => "nightbound"` appended to `keywords!` in `managym/state/src/card.rs` (preserves serde variant indices and existing card digests).
  - `Condition::DayNight(DayNight)` — one orthogonal condition for both "if it's day" and "if it's night" (not resolution-only; works in `Effect::If`, `intervening_if`, `StaticAbility`, and `ActiveIf`).
  - `Effect::SetDayNight(DayNight)` — "It becomes day." / "It becomes night." (CR 730.1).
  - `GameEvent::DayNightChanged { to: DayNight }` — emitted when `day_night` actually changes (`self.state.day_night != Some(to)`). Keeps `size_of::<GameEvent>() <= 56`.
- **Rules transitions:**
  - **Untap turn-based action (CR 502.2, 730.2):** In `Game::perform_turn_based_actions(StepKind::Untap)`, immediately after `self.phase_in(active)` (CR 502.1) and before `self.untap_all_permanents(active)` (CR 502.3), call `self.check_day_night_turn_transition()`:
    - `Some(DayNight::Day)` and `previous_turn_active_spells == 0` -> `self.set_day_night(DayNight::Night)`.
    - `Some(DayNight::Night)` and `previous_turn_active_spells >= 2` -> `self.set_day_night(DayNight::Day)`.
    - `None` -> no-op (CR 730.2).
  - **Entering with Daybound (CR 702.145b, 702.145d):**
    - In `zone_move_proposal` (and rechecked after `EntersAsCopy` selects its face): when entering `ZoneType::Battlefield` with `EntryFace::Front`, if `self.state.day_night == Some(DayNight::Night)`, the front face has `Keyword::Daybound`, and `default_content_pack().transforming_faces(...)` is `Some(_)`, set `entry.face = EntryFace::Transformed` (CR 702.145d; non-DFC Clones have no transforming faces and stay front-face up per CR 712.14a).
    - In `commit_zone_move` when `to_zone == ZoneType::Battlefield`, after installing the face/permanent and **before** emitting `GameEvent::CardMoved`: if `self.state.day_night.is_none()` and the entering permanent's effective front/shown face has `Keyword::Daybound`, call `self.set_day_night(DayNight::Day)` (CR 702.145b).
  - **Static transformation & restriction (CR 702.145c, 702.145f, 702.145g):**
    - `Game::transform_permanent` refuses to transform a permanent whose effective keywords include `Keyword::Daybound` or `Keyword::Nightbound` (CR 702.145c/f: can only transform via its daybound/nightbound ability).
    - `Game::set_day_night(to)` updates `self.state.day_night = Some(to)`, emits `GameEvent::DayNightChanged { to }`, and calls `self.sync_daybound_permanents()`.
    - `Game::sync_daybound_permanents()` has an O(1) early return when `self.state.day_night.is_none()`. Otherwise it collects every phased-in battlefield permanent that is front-face-up with effective `Keyword::Daybound` (when `Night`) or back-face-up with effective `Keyword::Nightbound` (when `Day`), turns all of them over **simultaneously** via `turn_over(..., FormTransition::Transform)` (incrementing `.transforms`), and emits `GameEvent::PermanentTransformed` (wired in Slice 2) after the whole batch has turned over.
    - Also called beside `self.refresh_control()` in `stabilization.rs` and after `end_turn_effects()` in `end_turn_modifiers()` so a werewolf regaining Daybound/Nightbound after losing abilities, or a manifested werewolf turning face up at night, transforms immediately per CR 702.145g.
- **Wire, observation, LLM-text, learning-token, and Academy shapes:**
  - **State hash & loop fingerprint:** Include `day_night` and `previous_turn_active_spells` in `managym/src/state/hash.rs` (and `loop_fingerprint`).
  - **Policy input (`observation_layout.rs` + `observation_encoder.rs`):** Append `76: IS_DAY => ("is_day", ValueLayout::FLAG)` and `77: IS_NIGHT => ("is_night", ValueLayout::FLAG)` to `player` (preserves 0..=75 prefix for pinned pilots; frozen input version v11 unchanged). `Keyword::Daybound` and `Keyword::Nightbound` use `FactKind::Keyword` rows (`"daybound"`, `"nightbound"`), matching `Keyword::Changeling` — no fixed card/permanent columns added.
  - **Raw observation / Python / JSON / Experience:** Add `day_night: Option<DayNight>` to `TurnData` (`observation.rs`), omit in `TurnJson` (`observation_json.rs`) and `LegacyTurnView` (`experience.rs`) when `None` (`skip_serializing_if = "Option::is_none"`), expose `day_night: str | None` (`"day"` / `"night"` / `None`) on `Turn` in `managym/src/python/bindings.rs` and `managym/__init__.pyi`, and record the non-breaking addition via `scripts/public_api.py record`.
  - **LLM text (`manabot/semantic/text_observation.py`):** Emit `"It is day."` or `"It is night."` beside `creature_died_this_turn` when `state.turn.day_night` is set; omit when `None`.
  - **Academy (`academy/ui/src/lib/types.ts`, `academy/ui/src/lib/board/Board.svelte`):** Add optional `day_night?: 'day' | 'night'` on `turn` and render a compact `"Day"` / `"Night"` indicator in the existing turn header line beside `creature_died_this_turn` (no extra vertical height, fits 1280×800).

### P2. Transform Triggers & Hand-Reveal Composition (CR 701.27e, CR 701.16)

- `GameEvent::PermanentTransformed { permanent: PermanentId, object: ObjectId }` + `EventKind::PermanentTransformed`, emitted after `turn_over(..., FormTransition::Transform)` succeeds (after the whole simultaneous batch in `sync_daybound_permanents`, so post-transform faces and static abilities are visible).
- `TriggerCondition::Transforms { subject: TriggerSubject }` indexed on `EventKind::PermanentTransformed`, matching the transformed permanent after the flip. Because "When this creature transforms into [Back Face]" is printed only on the back face, post-flip matching triggers exclusively on front→back transforms (never back→front) and naturally generalizes to any "Whenever a permanent transforms" card.
- In `Effect::Reveal` (`resolution.rs`), when `what` is `ObjectSelector::TargetPlayersZone { zone: ZoneType::Hand, .. }` or `ObjectSelector::Zone(ZoneType::Hand)`, call `self.reveal_hand(owner)` so `known_hand` updates alongside `CardRevealed` events. In `Effect::SelectCards`, map `ObjectSelector::TargetPlayersZone { zone: ZoneType::Hand, .. }` to `SelectionOrigin::Hand`. Revealing Eye then composes directly with `TargetClause(Opponent)` -> `Reveal` -> `SelectCards(min: 0, max: 1, nonland)` -> `[Move(Selected, Graveyard), ForPlayer(TargetClause(0), [DrawCards(1)])]` using the existing viewer-privacy and sampling paths (`inspects_zone`, `selection_zone_objects`).

### P3. Recipient Damage Trigger & Resolution Damage Binding (CR 510.2, 603.2c, 120.3)

- **Recipient damage trigger:**
  - `GameEvent::PermanentDealtDamage { permanent: PermanentId, object: ObjectId, amount: i32, combat: bool }` (trigger-only batch aggregate, exact mirror of `SourceDealtDamage`) + `EventKind::PermanentDealtDamage`.
  - `TriggerCondition::IsDealtDamage { subject: TriggerSubject, kind: DamageKind }` indexed on `EventKind::PermanentDealtDamage`.
  - `check_recipient_damage_triggers` in `flow/triggers.rs` sums all `GameEvent::DamageDealt { target: DamageTarget::Permanent(id), amount, combat, .. }` in the batch per `(permanent, object)` and emits one `PermanentDealtDamage` per damaged permanent. Binds `TriggeringAmount` = summed damage and triggering object = damaged permanent. Satisfies CR 510.2 (two blockers dealing simultaneous combat damage to Ill-Tempered Loner produce one trigger for the combined total; two damaged permanents under Howlpack Avenger produce two separate triggers).
- **Resolution damage binding:**
  - `EffectFrame::damaged: Vec<ObjectId>` populated in `EventBinding::Damage` from every `ProposedDamageTarget::Object(object)` whose `EventResult::committed` is `true` (cleared at each `DealDamage` / `Fight` batch so prevented damage never populates it).
  - `ObjectSelector::DamagedThisWay` — resolves to live objects in `frame.damaged` (matching `ObjectSelector::Moved` / `CreatedThisWay`). Unlocks Ballista Wielder (`ApplyContinuous(Matching(DamagedThisWay, creature()), CantBlock, UntilEndOfTurn)`) and any future "dealt damage this way" follow-up.

### P4. Graveyard-Exile Activation Cost & Linked-Exile Play Trigger (CR 602.2, CR 607.2a)

- **Graveyard-exile activation cost:**
  - `pub struct GraveyardExileCost { pub predicate: CardPredicate, pub count: usize }` on `managym_state::card`, with `#[serde(skip_serializing_if = "Option::is_none")] pub exile_from_graveyard: Option<GraveyardExileCost>` on `ActivatedAbilityDefinition` (preserves existing digests; `mana_parts()` rejects it so graveyard-exile costs are never treated as mana abilities).
  - `CostComponent::ExileFromGraveyard { predicate: CardPredicate, remaining: usize }` in `flow/payment.rs` — reuses graveyard-card offer/folding/exile logic from `CostComponent::Forage` and `Delve` (each chosen card exiles from the activating player's graveyard and records `How::Exiled`).
- **Linked-exile play trigger (CR 607.2a):**
  - `GameEvent::ExiledCardPlayed { player: PlayerId, exiled: ObjectId }` + `EventKind::ExiledCardPlayed`, emitted when a land is played from exile (`play_land` when prior zone was `ZoneType::Exile`) or when a spell cast from exile finishes committing (`finish_cast` in `play.rs` after costs are paid, CR 601.2i, carrying the exiled `ObjectId` captured in `begin_cast` / `AnnouncedSpell`).
  - `TriggerCondition::PlaysExiledWithThis { who: Actor }` indexed on `EventKind::ExiledCardPlayed`, matching when `who.includes(source_controller, player)` and `self.state.exile_links` contains a link with `link.exiled_object == exiled && link.linked_source() == source_linked_ability`. Handles both lands and spells, ignores cancelled casts, enforces CR 400.7/607.2a exact-incarnation linkage, and triggers even if played via another effect.

### P5. Turn-History Discard Count & `ControlsAtLeast.another`

- `PlayerTurnHistory::cards_discarded: u32` (`#[serde(default, skip_serializing_if = "crate::state::is_zero")]`), incremented in `commit_zone_move` whenever `discard.is_some()` for `owner` (covers effect discard, cost discard, cleanup discard, and replaced discards per CR 701.8c).
- `EffectValue::CardsDiscardedThisTurn(PlayerSelector)` (usable in `Condition::Compare`, non-resolution-only when `PlayerSelector::You`/`EachOpponent`/etc., exact mirror of `LifeGainedThisTurn` and `LoyaltyActivationsThisTurn`).
- Append `16: CARDS_DISCARDED => ("cards_discarded", ValueLayout::COUNT)` to `turn_state` in `observation_layout.rs` / `observation_encoder.rs`.
- Add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] pub another: bool` to `Condition::ControlsAtLeast`, excluding `source_id()` in `statics.rs` / `layers.rs` when `true` (preserves existing digests and accurately handles subtype-loss edge cases for Hungry Ridgewolf and Packsong Pup).

---

## 3. Build-Order Slices (Riskiest Primitive First)

### Slice 1 — Day/Night + 13 core cards — built (`c492e283b` + surfaces commit)
Engine in `managym/src/flow/day_night.rs` (`TurnState::day_night`/`previous_turn_spells`, untap check, `sync_day_night` at stabilization, enter-transformed at night, transform lock); player columns 76–77 `is_day`/`is_night`; daybound/nightbound keyword facts via `KeywordData::open_keywords`; `day_night` on observation JSON, experience protocol, Python `Turn`, LLM text, Academy turn line. Choices recorded in `scratch/questions.md`. Not yet covered by tests: Volatile Arsonist targeting, Riphook block restriction, Blossom-Clad two-mana output, Oakshade flash surcharge (all composed from existing primitives). Slice 2 should emit `PermanentTransformed` from `turn_over_permanent` (the shared path of `transform_permanent` and `sync_day_night`).

### Slice 2 — Transform triggers + Howlpack Piper, Concealing Curtains — built (`87924d6b9`, tests fixed `91c3aad3c`)
NOTE: Into the Night's discard is `Move(Selected, Graveyard)` from hand, which the engine commits as a discard, so Slice 5's discard count will see it. Activation tests in five-color fixtures need `spend_colorless` after `activate`, and constructed positions show single-target choices (`target_opponent`).

### Slice 3 — Recipient damage trigger + Ill-Tempered Loner, Ballista Watcher — built (`7a32c840e`)
`GameEvent::PermanentDealtDamage { object, amount, combat }` aggregated per damaged permanent in `check_recipient_damage_triggers` (before SBAs, so a lethally damaged Loner still triggers); `TriggerCondition::IsDealtDamage { subject, kind }`; `EffectFrame::damaged` set from committed `ProposedDamageTarget::Object` members in `EventBinding::Damage`, read by `ObjectSelector::DamagedThisWay` (separate from `this_way`, which mill/discard own). Tests: `ill_tempered_loner_triggers_once_for_simultaneous_damage`, `howlpack_avenger_triggers_for_each_damaged_permanent`, `ballista_wielder_keeps_a_damaged_creature_from_blocking`. Not covered: prevented-damage zero-trigger case (follows from `committed`). New tokens need the Slice 5 catalog freeze (pinned pilot / vocabulary Python checks after the extension rebuild).

### Slice 4 — Graveyard-exile cost + linked-exile play trigger + Kessig Wolfrider, Voltaic Visionary — built (`b31998130`)
`ActivatedAbilityDefinition::exile_from_graveyard: Option<GraveyardExileCost { predicate, count: u8 }>` → `CostComponent::ExileFromGraveyard { predicate, remaining }` (offer gate in `priority_actions`, candidates exclude the source, sorted by definition so copies fold; each exile commits and requires the remaining mana payable). `GameEvent::ExiledCardPlayed { player, exiled }` (trigger-only) from `play_land` and `commit_spell_payment` when the card leaves exile; `TriggerCondition::PlaysExiledWithThis { who }` matches via `Game::exiled_with_this` (exact source object + printed ability set; acquired/granted copies of the trigger are not matched — no card needs it). `token.wolf_3_2_r` added. Tests: `kessig_wolfrider_exiles_three_graveyard_cards_for_a_wolf`, `voltaic_visionary_transforms_when_its_exiled_card_is_played`, `voltaic_visionary_after_a_flicker_is_not_linked_to_its_exiled_card`. Not covered: large-graveyard search benchmark (Slice 5 / CI budget).

### Slice 5 — Turn-history discards + 13 composing cards — built (`6a835fedf`, `except` rework `fc78687f3`)
`PlayerTurnHistory::cards_discarded` (counted in `commit_zone_move` for every discard, Into the Night's included) → `turn_state[16] cards_discarded`, `EffectValue::CardsDiscardedThisTurn`, LLM text, Python, protocol schemas, Academy types. "Another Wolf or Werewolf" composes as `Condition::compare(each_other_you_control(..).count(), Ge, 1)` (Each's `except: This`, per steer 8e1ae467), so no `ControlsAtLeast` field. `Game::card_capture` boxed to stay under the 5248-byte `Game` ceiling. 13 cards with directed tests in `cards/tests/cards/vow.rs`. Catalog freeze moved to Slice 6 (after the remaining engine changes).

### Slice 6 — Transform cause, DayNightChanged, steer tests: built (abecb1131, 40888f434)
`TransformCause` + `Game::can_transform`; `GameEvent::DayNightChanged { from, to }` with `TriggerCondition::DayNightChanges`; Academy `day_night` tell; the five steer tests in vow.rs/engine_events.rs.

### Slice 7 — Catalog freeze: done (registered `damaged` execution field, public API record, fixtures b80f7a48d)
Python checks pass (pinned pilot, record vocabulary/coverage, named layout, public API, text observation); tour written.

### Slices 8–10 — first concept review (540a6e887) fixes: built (`2c77a2d7a`..`59ca0e4e6`, `05f3ee818`, fixtures `513807bd3`)
Sync at stabilization, night entry face, wire values, Arsonist batch, reserved
graveyard exiles, linked pair by firing set, `DecisionContext.day_night`.

### Slices 11–13 — second concept review (2915ccbb4) fixes and synergies: built
Rules timing `c5861a5fe`; shared graveyard reservations and memory-row
day/night flags `5d2aa410d`, `03a539b43`; keyword catalog `c28615fd0`;
fixtures `2ef43a672`; §4 scenarios 1–4 `92955420e` (vow root 56 pass, debug).
§4 scenario 5 is covered by the review's closed-deck Curtains/Visionary controls.

## Concept review of 92955420e (`scratch/concept-review.html`, commit 3075a2ebf)

All eight findings are "Fix here", each from a directed probe. Passing
controls to keep: Villager entering mid-ability establishes day before the
next instruction (and in a restored Modal); memory flags separate day/night
records while the old saved prefix and old-width archives read unchanged;
Wolfrider reservation survives snapshot restore with stale Command rejected,
manual payment offers ordinary and Human-restricted red, auto spends the
restricted red (receipt: three mana, three exiles); Arsonist/Loner/Avenger/
Wielder/Wolf Strike recipients, prevented hit gives Loner nothing; closed-deck
Revealing Eye choose/decline and Visionary land play reproduce on forks;
pinned pilot, LLM field coverage, schemas, public API pass.

- **R1 Forage admission skips delve.** `play.rs::can_pay_cast_with_targets`
  returns on `forage_or` before `spell_help`; `payment.rs::can_forage` and
  `forage_objects` ask about mana alone. Repro: Teval + one Swamp + four Hill
  Giants in graveyard + Feed the Cycle → castable false (two Swamps passes).
  For each forage option reserve its Food/graveyard cards, then ask the
  existing payer (with delve permission) about the rest; use the same answer
  for the offer and the next choice. Controls: one-Swamp/four-cards casts,
  three cards/one Swamp/no Food fails; fix `blb.rs:84-91`'s extra Swamp.
- **R2 Graveyard exile cost makes a mana ability non-mana.**
  `state/src/card.rs::mana_parts` bails on `exile_from_graveyard.is_some()`,
  which also drives `is_mana_ability`. Repro: "{T}, exile a card from your
  graveyard: Add {R}" goes on the stack, pool 0 (also with `count: 0`).
  Classify by output (CR 605.1a); let the cost use the same reservation and
  payment path when activated inside another payment, without reusing the
  parent's reservation. `count: 0` must behave as no cost. Keep Wolfrider's
  Wolf on the stack and Weaver's mana immediate.
- **R3 Entry face ignores granted daybound.** `day_night.rs:165` requires
  printed daybound then subtracts `LayerBoard.daybound_losses`. Repro: at
  night, a static granting daybound to other creatures + Concealing Curtains
  cast → enters front and transforms (ChooseTarget) instead of entering as
  Revealing Eye with no trigger. Replace `layers.rs::EntryCoverage` and
  `daybound_losses` with an entry-characteristics query that applies the
  layer operations in order to the prospective face under its controller.
  Keep loss-only, source-relative, copy, token (front, then transforms) and
  face-down controls.
- **R4 Transform trigger lost when abilities go away in the same
  resolution.** Repro: Curtains activation with "this loses all abilities
  until end of turn" right after its transform → Priority, stack 0; the Eye
  should trigger. `resolution.rs::execute_frame_effect` drains only after
  `SetDayNight`; `TransformSource` relies on `settle_day_night`. Match
  occurrences right after the complete transform operation (look-ahead,
  CR 603.10 / 701.27f–g), place triggers at the priority boundary, one
  eligibility check against the borrowed layer view for both causes, batch
  day/night turns before matching. Targets `zones.rs::can_transform`,
  `commit_transform`, `day_night.rs::sync_day_night`,
  `triggers.rs::process_game_events`.
- **R5 Previous-turn cast count lost.** `game.rs:874-887` saves the count only
  if day/night is set or something is phased out at turn end. Repro: neither,
  Gray Ogre removes abilities on your turn, cast Villager, pass → day
  established at opponent's turn start, next upkeep sees previous 0 → night.
  Capture where `TurnState::advance_step_position` clears `spells_cast`,
  always; keep the first-turn exception, hash and restore; check pinned replay
  fixtures. Fix stale comments (monarch references in `event.rs`,
  `decision_memory.py`, public stub → CR 732; transform-count guard in
  `resolution.rs` → 701.27g).
- **R6 LLM history misses day/night changes between decisions.** Repro: Ogre
  activation makes night then day; `capture_decision(viewer, 32)` history
  `[]`. Project committed `DayNightChanged` into bounded viewer-safe capture
  history and render it in order (`agent/policy_history.rs::record`,
  `decision_capture.rs::capture_decision`,
  `manabot/semantic/text_observation.py`). No new learning column or old
  policy-input meaning change; history-off captures unchanged.
- **R7 Engine lib tests don't compile.** `flow/target_authority_tests.rs:1782`
  calls `trigger_condition_fires` with the old five arguments. Pass source,
  controller, presence, ability-set context; keep the namesake/second-cast
  assertion. Run `cargo test -p managym-engine --features fixtures --lib`
  filters `state_edit` and the target authority test.
- **R8 Memory chunk copied three times.** `MemoryStore._intern` miss: freeze
  blocks, `chunk_key(rows)` re-serializes, `Chunk.__post_init__` copies again.
  Hash and intern from the same immutable blocks; validate old archives
  against original bytes before padding. Keep collision checks, read-only
  payloads, weak interning, stream-local ownership
  (`manabot/env/memory_store.py`).

### Slice 14 — transform and day/night rules (R3, R4, R5, R7): built (`69492f6eb`)
Entry face reads a probe clone's layer view (no second list); instruction
transforms match at once; count captured at `spells_cast` clear and consumed
by the untap check (zero at decisions, so day/night state digests can move);
vow root 59 pass in debug, lib `state_edit`/target-authority pass. Extension
rebuild and fixture refresh deferred to Slice 15's release check. card-perf:
the probe clones `Game` once per transforming card entering at night.

### Slice 15 — forage, history, memory (R1, R6, R8): built (`f81741ce8`, `ca6d7f303`, `5085c01b1`)
Forage admission/offers ask the helped payer with forage's cards held back
from delve (`help.rs::payable_after_forage`); capture history records
`HistoryKind::DayNight` (amount 0 day, 1 night) that the policy encoder skips
and that never displaces a policy row (policy rows bounded at 32, day/night
rows at 32); `MemoryStore._intern` freezes rows once (`frozen_rows`).
Tests: blb `feed_the_cycle_forage_and_delve_share_the_graveyard` (3 vs 4
cards, one Swamp), lib `day_night_rows_leave_policy_rows_unchanged`,
`capture_history_records_day_night_changes`, Python text render and
`test_interning_freezes_rows_once_and_shares_them`.

### Slice 16 — graveyard-exile mana abilities (R2), then release check
`state/src/card.rs::mana_parts` conflates "is a mana ability" (CR 605.1a,
by output) with "costs the mana-upfront path can pay". Split them: classify
by output; the mana activation path (`flow/mana.rs::activate_mana_ability`,
`flow/decision.rs::ManaUpfrontActivation`) pays a graveyard-exile choice
before output (reserving cards like `graveyard_exile_objects`, never the
parent payment's reservations); the payment model's sources
(`flow/mana.rs:3534`, `mana/coupled.rs:183`) leave such abilities out of
automatic plans (the cards are the player's pick, like delve). `count: 0`
normalizes to no cost. Keep `mana/tests.rs` installed-card classification
test and Wolfrider on the stack, Weaver immediate. Then the release check:
extension rebuild, `scripts/refresh_academy_fixtures.py`, public API, pinned
pilot, schemas, vow root and touched suites in debug; R6 moves capture
digests for day/night games.

## Deferred findings
- §5 stress states (card-perf, `managym/examples/bench_states.rs`), including
  the no-bound-permanent board beside 4/8/16 Werewolves (F1 cost) and
  recipient aggregation's per-hit vector search (measure distinct vs repeated
  recipients before changing it). No throughput comparison has been run.

---

## 4. Cross-Batch Synergies & Interaction Checks

Record these multi-card scenarios in `managym/cards/tests/cards/vow.rs` (placed after per-card tests per `managym/cards/tests/cards/README.md`):

1. **Full Day -> Night -> Day Werewolf Cycle:** Fearful Villager establishes Day -> pass turn with 0 spells -> Untap flips to Night -> Howlpack Piper flips into Wildsong Howler (triggers at Upkeep) + Avabruck Caretaker flips into Hollowhenge Huntmaster + Wolf Strike deals buffed bite damage -> opponent casts 2 spells on their turn -> Howling Moon makes a 2/2 Wolf on spell #2, and next Untap flips back to Day (all Nightbound permanents flip simultaneously without triggering Wildsong Howler).
2. **Into the Night + Ragged Recluse + Pack Triggers:** Cast Into the Night discarding 2 cards -> becomes Night immediately (flipping board werewolves mid-main-phase), draws 3, sets `cards_discarded == 2` -> at end step Ragged Recluse transforms into Odious Witch.
3. **Howlpack Avenger + Ballista Wielder + Volatile Arsonist Damage Chain:** Volatile Arsonist attacks and deals simultaneous damage to own creature + opponent -> Howlpack Avenger triggers on the damaged friendly permanent and redirects damage -> Ballista Wielder pings an opponent's blocker so it can't block.
4. **Howlpack Piper + Ascendant Packleader + Packsong Pup + Flourishing Hunter:** Piper puts Flourishing Hunter (MV 6, 6/6 Wolf Spirit) onto the battlefield from hand, untapping Piper because Hunter is a Wolf, while putting a non-Wolf (e.g. Desperate Farmer) leaves Piper tapped; Hunter gains life from other creatures' greatest toughness, and casting MV >= 4 spells grows Ascendant Packleader.
5. **Privacy, Replay, & Fork Invariants:** Run Concealing Curtains (opponent hand reveal + optional discard) and Voltaic Visionary (exile top + play land/spell) under closed decklists, verifying viewer-safe observations, deterministic replay from recorded Commands, and fork isolation.

---

## 5. Stress States for `card-perf`

Large-board shapes introduced by MTG-577 that could grow superlinearly in payment search, legal-action enumeration, layer evaluation, trigger indexing, or observation encoding — to be measured before/after in `card-perf` via `managym/examples/bench_states.rs`:

1. **Simultaneous Day/Night Flip + Transform Triggers (`daybound-flip`):** N copies (4, 8, 16) of Daybound/Nightbound permanents including **Howlpack Piper**, **Avabruck Caretaker**, and **Child of the Pack** transitioning Day -> Night (via **Into the Night** or Untap turn-based action) and Night -> Day. Stress-tests `sync_daybound_permanents()`, layer-cache invalidation on bulk `turn_over`, `PermanentTransformed` trigger fan-out, and `FactKind::Keyword` observation rows.
2. **Multi-Clause Optional Targeting (`volatile-arsonist`):** **Volatile Arsonist // Dire-Strain Anarchist** attacking into N creatures + N planeswalkers (4, 8, 16) to verify legal target enumeration across 3 independent `up_to(1)` clauses (Creature, Player, Planeswalker) stays linear/bounded rather than cross-product blowup.
3. **Board-Wide Recipient Damage Triggers (`howlpack-avenger`):** 1–4 copies of **Howlpack Avenger** + N friendly creatures (4, 8, 16) taking simultaneous combat or spell damage. Stress-tests `check_recipient_damage_triggers` batch aggregation, trigger ordering offers, and `AnyTarget` placement.
4. **Large-Graveyard Exile Activation (`kessig-wolfrider`):** **Kessig Wolfrider** with N distinct cards (4, 8, 16) in graveyard at priority and during `CostComponent::ExileFromGraveyard` payment choices, checking payment-search calls/states and interchangeable-card folding.
5. **Large-Hand Any-Number Discard (`into-the-night`):** Resolving **Into the Night** with N distinct cards (4, 8, 16) in hand (`SelectCards` with `min: 0, max: CardsInHand`), verifying `SelectCards` action space and continuation encoding stay linear in hand size.
6. **Multi-Color Mana Dork Payment (`blossom-clad-werewolf`):** N copies (4, 8, 16) of **Weaver of Blossoms // Blossom-Clad Werewolf** (each producing 2 mana of any one color) at priority `actions` and `step:cast` to confirm the mana payment solver folds identical 2-mana-of-any-color dorks without exponential blowup.

---

## 6. Invariants & Guardrails

- **Complete offers:** Never cap `SelectCards`, `ExileFromGraveyard`, or multi-clause `TargetClause` legal offers; rely on existing interchangeable-object folding (`flow/interchangeable.rs`).
- **Frozen input versions:** Keep v11 unchanged; only append `player` columns (`is_day`, `is_night`) and `turn_state` column (`cards_discarded`) so saved checkpoints and pinned pilots slice their existing prefixes cleanly.
- **Patch-clean public API:** Only non-breaking addition (`Turn.day_night: str | None`) in `managym/__init__.pyi`, recorded with `uv run python scripts/public_api.py record`.
- **Viewer privacy & determinism:** No hidden-zone leakage in `Reveal` + `SelectCards` (Revealing Eye), `LookAndSelect` (Wildsong Howler), or `ExiledCardPlayed` (Voltaic Visionary); `GameState::day_night`, `TurnState::previous_turn_active_spells`, and `PlayerTurnHistory::cards_discarded` all participate in `state/hash.rs`.
- **Clean tree on step exit:** Commit `scratch/plan.md` before finishing this step.
