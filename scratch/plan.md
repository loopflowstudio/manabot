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

### Slices 14–17 — third concept review (3075a2ebf) R1–R8 and release check: built
Transform/day-night rules `69492f6eb`; forage+delve, day/night capture
history, memory interning `f81741ce8`, `ca6d7f303`, `5085c01b1`;
graveyard-exile mana abilities `38c575e6d`; extension rebuilt, fixtures
`feaca97d8`; release-check suites passed (full suites to CI).

### Slice 18 — one payer for graveyard-exile mana (old F1–F3): built (`0b0415cb4`)
Engine lib 608 pass (debug). Slice 18b (Food feeding delve) dropped; see R2.

### Slices 19–20c — fourth review (e7b0cffd2) R1, R3–R9 and release check: built
R1/R6–R9 `21cad2c6d`; R3 payer allocation (`Obligation::Delve`, forage as
`Exile`) `4747d6a83`; R4/R5 coupled withholding and post-exile output
pricing `e9fc4f998`. Release check (20c, debug): engine lib 614, vow 61,
blb 77, tdm 21; extension rebuilt; public API and pinned pilot pass;
Academy fixture refresh changed only match ids/frame hashes (discarded).
R2 deferred (below).

## Sixth concept review of bbf55f982 (`scratch/concept-review.html`, d89b7d140)

Reviewed after the ship-review cuts and the sync to b3c40ef4d. Passing
controls: day/night designation and cast count, Piper/Caretaker turning
together, copies not counted; Arsonist/Loner/Avenger/Wielder recipients;
Visionary link (flicker loses it, Koh keeps both); Revealing Eye closed-deck
reveal and restore; Wolfrider batch exile, restricted-mana spends, fork/root
witnesses; debug Rust rules/scenarios/conformance/VOW/observability, pinned
pilot, LLM text, Academy schemas, public API, demo prefixes and navigation
positions.

- **R1 Wolfrider not offered when its mana source supplies the third card.**
  Clone copying a Sculpture Treasure creature token (registered cards),
  two cards in graveyard: Wolfrider omitted; sacrificing Clone first then
  offers it. Priority vetoes by count
  (`payment.rs::can_pay_activation_graveyard_exile`) and live payment asks
  exile picks before mana. Same substance as deferred cast-sequence R2/F1.
- **R2 Entering face chosen before replacements.** Synthetic probes only:
  a daybound entrant with a copy replacement skips the copy prompt at night;
  an ability-removal static still lets Villager enter back face up. Same
  substance as deferred F2, now with the ability-removal variant.
- **R3 Integration with PR 703** (open at aa7fb23f6): its
  `Transforms { subject, into, or_enters }` and `TurnCasts.last_turn_player`
  overlap this PR's transform trigger and `previous_turn_spells`. Whichever
  lands second unifies them.
- **R4 Recipient damage lookup is linear** in
  `triggers.rs::check_recipient_damage_triggers` (496 failed comparisons at
  32 recipients); unmeasured.
- Fixed here: `GraveyardExileCost` doc now says picks are reserved and
  exiled in one batch.

**Disposition (mark for ship-review): advance.** The ship-review steer said
"No new concept-review slices; new findings go to `scratch/questions.md`."
R1/R2 restate already-deferred findings (R1 now with registered cards: the
Clone-of-Treasure-creature line); R3 belongs to whichever PR merges second;
R4 is a measurement. Alternative passed over: an implement pass for R1 alone,
which would repeat the payer spot-fix pattern the cast-sequence Task owns.

## Deferred findings
- **Cast sequence ownership (R2, review F1, F3, F5, F6).** New Task: the
  announcing operation owns the spell's stack appearance and origin (CR
  601.2a; keep cast-from zone and Visionary links), the mana-ability window
  precedes cost payment, and cost payment follows actual zone transitions in
  a legal order (CR 601.2g–h, 602.2b, 605.3a, 111.8, 702.66), shared by
  search and live play. Reproductions: Teval + Mountain + Thrill + Hill
  Giant (should cast); Feed the Cycle + one Swamp + nontoken Food, empty
  graveyard (should cast; token and exile-redirected sacrifice must not
  delve); Thrill + Ogre exiling the discarded card (must not); Wolfrider +
  ready Clone copying a Sculpture Treasure creature + two graveyard cards
  (should offer; sixth review R1, registered cards); F3
  Think Twice flashback (should not). Fold F6's one reservation
  representation and F5's active-frame decision context (source/cost/picks
  from the active mana frame, enclosing spell kept as caller; both viewers,
  across a snapshot) into it. Keep tap-then-sacrifice (waterbend test),
  token disappearance, redirected sacrifices; exercise saved Commands,
  viewer frames, triggers and fork witnesses before changing move timing.
  Prior art: Phase composite regression T3, Forge CostExile, XMage
  DelveTest.
- **Copy before night face (F2).** Small Task: move the entering-face
  choice into `member_question` at CR 616.1d precedence after copy
  (616.1c), re-evaluate after each replacement; test choose-Ogre,
  decline-→-Fearsome-Werewolf with zero transforms, counter-granted
  daybound, ability-removal static on the entrant (enter front face up;
  sixth review R2), native restore at the copy prompt. Forge orders copy before
  transform. Also fix the stale CR 712.14 citation on
  `battlefield_entry_face` and the duplicate `arsonist_attack` comment.
- **Bargain cost permissions (F4, pre-existing on main).** Bug Task: pass
  the proposed sacrifice with the ordinary cast's `spell_help` permissions
  and casting reservation in `can_pay_cast_with_targets`; reproduce with
  Teval + Howling Moon + Plains + Hill Giant in graveyard.
- **PR 703 integration (R3).** At the second merge, one transform trigger
  (Wildsong Howler's printed ability once, Revealing Eye's resulting-face
  condition) and one last-turn cast record replacing `previous_turn_spells`;
  verify extra turns, first turn, both entry paths, recorded token names.
- **Crowded-board damage grouping (R4).** Measure Blasphemous Act with and
  without an Avenger listener at several board sizes; if it matters, index
  totals by object keeping first-hit order.
- Section 5 records the card-perf measurements and the scope for engine-measure.

---

## 4. Cross-Batch Synergies & Interaction Checks

Record these multi-card scenarios in `managym/cards/tests/cards/vow.rs` (placed after per-card tests per `managym/cards/tests/cards/README.md`):

1. **Full Day -> Night -> Day Werewolf Cycle:** Fearful Villager establishes Day -> pass turn with 0 spells -> Untap flips to Night -> Howlpack Piper flips into Wildsong Howler (triggers at Upkeep) + Avabruck Caretaker flips into Hollowhenge Huntmaster + Wolf Strike deals buffed bite damage -> opponent casts 2 spells on their turn -> Howling Moon makes a 2/2 Wolf on spell #2, and next Untap flips back to Day (all Nightbound permanents flip simultaneously without triggering Wildsong Howler).
2. **Into the Night + Ragged Recluse + Pack Triggers:** Cast Into the Night discarding 2 cards -> becomes Night immediately (flipping board werewolves mid-main-phase), draws 3, sets `cards_discarded == 2` -> at end step Ragged Recluse transforms into Odious Witch.
3. **Howlpack Avenger + Ballista Wielder + Volatile Arsonist Damage Chain:** Volatile Arsonist attacks and deals simultaneous damage to own creature + opponent -> Howlpack Avenger triggers on the damaged friendly permanent and redirects damage -> Ballista Wielder pings an opponent's blocker so it can't block.
4. **Howlpack Piper + Ascendant Packleader + Packsong Pup + Flourishing Hunter:** Piper puts Flourishing Hunter (MV 6, 6/6 Wolf Spirit) onto the battlefield from hand, untapping Piper because Hunter is a Wolf, while putting a non-Wolf (e.g. Desperate Farmer) leaves Piper tapped; Hunter gains life from other creatures' greatest toughness, and casting MV >= 4 spells grows Ascendant Packleader.
5. **Privacy, Replay, & Fork Invariants:** Run Concealing Curtains (opponent hand reveal + optional discard) and Voltaic Visionary (exile top + play land/spell) under closed decklists, verifying viewer-safe observations, deterministic replay from recorded Commands, and fork isolation.

---

## 5. Performance

### Card-perf after the FRA sync · 2026-12-02

Measured `a0a18a35f` against the last merged main commit `b3c40ef4d` on one
Apple M4 Max with rustc 1.98.1. The two revisions have identical curated
benchmark sources. Both release builds used the locked dependencies and
default features. Each default executable ran once under `/usr/bin/time -l`
after compilation. The comparison uses whole-process retired instructions.

| Default release workload | Base instructions | Candidate instructions | Change |
|---|---:|---:|---:|
| `bench_steps`, 512 games | 36,211,416,608 | 35,553,513,087 | −1.82% |
| `bench_search`, 120 Search-64 replies | 616,859,727,337 | 612,419,347,780 | −0.72% |

Both builds made 117,146 steps with zero capped games and digest
`14376018159429316568`. Every search decision had the same action count.
Each seed completed 40 decisions with zero cap hits and matching scores.

| Search seed | Simulations | BLAKE3 score digest on both builds |
|---|---:|---|
| 1 | 8,640 | `e4955bc8b7e09297bcc86f3a6f9f391cfd81fe7333f1e1d431b4110d4c88fe8a` |
| 2 | 7,360 | `ae1e20eb60e423777d2105a57cc675bf4449fb3c791e428a69d4a62b38c8e087` |
| 3 | 6,784 | `70c447c18e3c0622f63a2b85a784b155b01e49eab6472a7e98e6d3478300cc64` |

#### New-card stress states

The eight catalog recipes from `acf6964da` ran against the candidate in a
temporary source snapshot. A ninth recipe replaced Howlpack Avenger with
one Hill Giant, keeping night, Pyroclasm and the number of damage recipients
fixed within each pair. Sizes were 4, 8 and 16. The temporary harness read
macOS `proc_pid_rusage` (`ri_instructions`) immediately around each operation
and took the median of three forks. Setup, forking and result hashing were
outside the counter interval. The 276 `actions,step,search` rows produced
digest `74199f6c712f8c4fda261fe5b431d6d80df3c1a697ff289bfe1c087e45a99eb9`.

| Operation | N = 4 | N = 8 | N = 16 | Counted work |
|---|---:|---:|---:|---|
| Into the Night transforms the pack | 269,291 | 398,010 | 808,247 | 8 / 24 / 96 trigger sources examined for 2 / 3 / 6 Wildsong Howler triggers |
| Into the Night over Gray Ogres | 173,018 | 187,136 | 215,031 | Zero transform sources examined |
| Fearful Villager enters the pack at night | 136,748 | 195,772 | 350,362 | Zero entry triggers fired |
| Pack returns to day at untap | 286,633 | 478,054 | 951,656 | All N pack members and the Villager returned to their front faces |
| Volatile Arsonist attacks | 107,269 | 148,696 | 261,461 | One trigger, then separate creature, player and planeswalker choices |
| Pyroclasm hits Avenger and N Hill Giants | 199,653 | 307,264 | 537,404 | 5 / 9 / 17 trigger sources examined and matched |
| Pyroclasm hits N + 1 Hill Giants | 131,184 | 176,981 | 284,528 | Zero recipient triggers |
| N blockers deal damage to Ill-Tempered Loner | 137,780 | 213,432 | 327,355 | One trigger for the combined damage at each size |
| Kessig Wolfrider activates | 67,933 | 83,213 | 119,380 | N first-exile offers, zero payment search calls |
| Select Wolfrider's first exile | 101,962 | 99,581 | 141,483 | Zero payment search calls or states |
| Into the Night resolves with N cards to discard | 163,908 | 179,220 | 228,902 | 5 / 9 / 17 discard-or-finish offers |
| Blossom-Clad Werewolf activates to pay for Grim Tutor | 379,615 | 734,746 | 1,729,238 | 66 / 126 / 246 payment calls and 43 / 83 / 163 states |

Bounded search performs four simulations per legal offer. Wolfrider's
first-exile reply grew from 10.3M to 22.2M to 56.2M instructions for
16 / 32 / 64 simulations, with zero payment search calls. Blossom-Clad's
payment reply used 15.7M / 55.1M / 283.4M instructions for 20 / 36 / 68
simulations. The existing Paradise Druid after-tap control also grew
superlinearly at the same simulation counts (84.4M / 306.9M / 1,684.7M).
The separate `delve-graveyard` and `paradise-druid-taps` control run used
`step:choice,step:activate,search` and produced digest
`11211c6652fb609658d50f53f9ed850ab1c37381c9e1e2cdd066d4afd95dcefb`.

**Route to optimize.** Scope `engine-measure` to the final priority pass
that resolves Into the Night in `daybound-flip`. At dusk each of the N
transformations examined every Wildsong Howler, giving 16 × 6 = 96
source examinations for six triggers. The Gray Ogre control examined zero.
Both curated benchmarks stayed under the regression threshold. General
board-wide grants, mana search and the cost of simulating each legal
offer remain with `engine-performance`.

#### Engine-measure · 2026-12-02

Re-ran the candidate `d85e9943a` release benchmarks (default features) and
reused the card-perf base readings. `bench_steps` reproduced digest
`14376018159429316568` over 117,146 steps in 35,413,069,341 instructions
(base 36,211,416,608). `bench_search` reproduced all three BLAKE3 score
digests in 612,199,682,801 instructions (base 616,859,727,337).

The CPU samples (`sample`) put `bench_steps` time in observation
construction: `memmove`, `Observation::definition_counts`,
`populate_permanents`, `action_focus`, state-based batches and layer
evaluation. `bench_search` time sits in `priority_action_space`,
`suspended_decision_action_space`, `reserve_mana_callers`,
`permanent_matches_spec`, layer evaluation and `effective_spell_cost`. This
branch changes none of those functions. They are pre-existing global
hotspots and belong to `engine-performance`.

The one superlinear path this branch adds is dusk: each transformation
examines every Wildsong Howler, so 16 / 6 gives 96 examinations and adds
about 0.6M instructions once per night. That is about two average
`bench_steps` steps (~302k instructions each) per day/night change. The
ship-review steer deliberately removed the transform-observer index (#7)
that would have avoided this cost. **No slices planned.** The profile
shows no bottleneck that this branch introduced and is worth the added
mechanism. The planned 12-permanent dusk point was not run, because the
4/8/16 series already shows the scaling.

#### Performance review after the transform sync · 2026-12-02

**Iterate on control refresh during simultaneous transforms.** The preceding
pass measured the mixed pack and proposed no implementation slice. The sync
at `5c0438722` brought main's single-permanent control refresh into
`commit_transform`, which day/night calls once per permanent. The earlier
measurements predate this combination.

Compared `5c0438722` with its main parent `04607e84c` on one Apple M4 Max
with rustc 1.98.1, locked default-feature release builds and identical
curated benchmark sources. Each arm ran once under `/usr/bin/time -l`.

| Workload | Base instructions | Candidate instructions | Change |
|---|---:|---:|---:|
| `bench_steps`, 512 games | 35,812,374,163 | 35,651,616,833 | −0.45% |
| `bench_search`, 120 replies | 615,687,426,683 | 618,289,025,799 | +0.42% |

Both arms reproduced 117,146 steps, zero caps and digest
`14376018159429316568`. All 120 search action counts, all three full score
digests listed above, and the per-seed simulation and cap counts matched.
Separate two-second CPU samples on both arms put step cost in permanent
observation construction and memory copying, and search cost in priority
action enumeration and layer evaluation. The small search increase reverses
the earlier reading. These runs establish no general speedup. The candidate
passed 48 VOW, 98 observability and 20 frozen semantic conformance debug tests.

The final priority pass resolving Into the Night was measured at 4, 8, 12,
16 and 32 transforming permanents, using the median retired instructions
over three forks. In the original mixed pack, the 12-permanent point
examined 48 sources for four Howler triggers (571,248 instructions).
At 32 it examined 352 sources for eleven triggers (2,113,190 instructions).
The existing ship-review decision covers that listener-index trade-off.

To isolate control refresh, every transforming creature was a Fearful
Villager. One Confiscate controlled an opposing Hill Giant throughout the
operation. A second run replaced Confiscate with a friendly Hill Giant.
Both fixtures turned over the whole pack and examined zero trigger sources.

| Villagers | Boards built with Aura | Without Aura | Instructions with Aura | Without Aura |
|---:|---:|---:|---:|---:|
| 4 | 5 | 2 | 265,235 | 222,639 |
| 8 | 9 | 2 | 331,861 | 261,282 |
| 12 | 13 | 2 | 427,782 | 313,870 |
| 16 | 17 | 2 | 526,780 | 344,581 |
| 32 | 33 | 2 | 1,064,041 | 530,176 |

With 32 Gray Ogres in the Villagers' places, the same spell with the Aura
built one board and retired 288,698 instructions. The excess grows because
each flip invalidates the layer board and `refresh_control_with` rebuilds
it while the Aura is present. The comparison identifies avoidable work.
Savings from batching still need measurement.

The temporary harness uses the `daybound-flip` and `daybound-control` recipes
from `acf6964da` with `--sizes 4,8,12,16,32 --layers step:resolve`. It checks
dusk, night entry and dawn. The ordered post-step state and action digests are
`3c15b56a0350a6b5847ec0ccd3ae1268c015d13deae7af7233ce6c4b7f48f4ab`
for the mixed pack, `a368821152216e613479d23702984a7465cec264a4f2e8e20280544fb4743f03`
for the Villagers and `014bfe32a33ac1fef44b68aad7ca43c2dbddbd16258df4d3a9af5303b7930aeb`
for the Villagers with Confiscate. The harness, profiles and raw rows are in
`/tmp/mtg577-final-review.ZLXkBB` on the measurement host.

#### Simultaneous transform control refresh · 2026-12-02

Built in `694be8e9d`. A day/night group turns over, refreshes control once,
then emits its transform events in the original order. An instructed
transform shares the same operation for its one permanent.

Compared to the preceding review's before arm on the same M4 Max. The
30 dusk, entry and dawn checkpoints in each of the three fixtures reproduced
the exact state and action digests above. Trigger counts and source
examinations matched at every checkpoint.

| Villagers under the Confiscate fixture | 4 | 8 | 12 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| Dusk board builds before | 5 | 9 | 13 | 17 | 33 |
| Dusk board builds after | 2 | 2 | 2 | 2 | 2 |
| Median retired instructions after | 239,157 | 260,581 | 309,514 | 333,463 | 503,775 |

The 32-Villager dusk retired 52.7% fewer instructions. On the corresponding
dawn, which also turns the Villager that entered at night, board builds
fell from 37 to 5 and instructions from 1,155,703 to 560,031. Night entry
still built one board. At dusk the mixed pack and the Villagers without
Confiscate still built two boards at each measured size.

The default-feature release `bench_steps` reproduced 117,146 steps, zero
capped games and digest `14376018159429316568`. Retired instructions
changed from 35,651,616,833 to 35,635,132,821 (−0.05%). `bench_search`
reproduced all 120 action counts, per-seed simulation and cap counts, and
the three score digests above. Instructions changed from 618,289,025,799
to 618,615,732,621 (+0.05%).

The Wildsong Howler scenario checks the ordered day/night and transform
events, the two resulting faces, and the library choice for the controller
who stole the Piper. The Into the Night scenario commits the resolving
priority pass on two equivalent roots and checks both Villagers before the
discard choices. Desperate Farmer still transforms once for simultaneous deaths.
The debug payment witness and all three `bench_states` self-tests passed.
The latter needed `1619d6059` to read the observed deathtouch keyword from
the current keyword set. The directed stale-board, forked control/phasing and
direct-payment versus search tests also passed in debug.
Raw candidate rows and the comparison are in `/tmp/mtg577-batched.pOa1p9`.

#### Performance decision, pass 2 · 2026-12-02

**Advance.** The previous pass isolated a layer-board rebuild for each
simultaneous transform under Confiscate. Batching control refresh removed
that dependence on pack size. At 32 Villagers, dusk went from 33 builds to
2 and dawn from 37 to 5, saving 52.7% and 51.5% of retired instructions
respectively. All 90 stress checkpoints retained their fixture digests and
trigger counts. All 48 VOW debug scenarios passed again, including the
stolen Piper's controller choosing for Wildsong Howler.

Compared the retained M4 Max default-feature release results directly
against the branch base. The base measured at `04607e84c` has identical
engine and benchmark sources to the synced base `83833e827`. The measured
candidate at `694be8e9d` has identical engine and curated benchmark
sources to the reviewed head `b16682290`.

| Retired instructions | Branch base | Reviewed candidate | Change |
|---|---:|---:|---:|
| `bench_steps` | 35,812,374,163 | 35,635,132,821 | −0.49% |
| `bench_search` | 615,687,426,683 | 618,615,732,621 | +0.48% |

The step digest, all 120 search action counts, per-seed simulations, caps
and score digests matched. Fresh three-second candidate CPU samples and
the base samples showed memory copying, layer evaluation and event
processing on both arms. They identified no further branch-local target
for the small search increase. General engine costs remain with
`engine-performance`.

The mixed pack still examines every Howler for each transform (96 source
examinations at 16 permanents and 352 at 32). This superlinear dispatch
cost remains the trade-off accepted in ship-review cut #7. The measured
gain applies to control refresh during a simultaneous transform.

#### Compress after the performance review

Transform eligibility now returns the destination faces for the batch to
install. Control refresh and event order still follow the whole batch.
The 47 VOW scenarios passed, including the stolen Piper's trigger and
the combined Wolfrider test for reserved choices and one graveyard-leave
trigger. Feed the Cycle's directed forage scenario passed for the shared
graveyard choice check. Section 5's performance numbers are from the
preceding measured commits.

## Publication verification · 2026-12-02

Synced `6d59deef5` onto `main` with no conflicts. All 32 requested card
definitions are registered. The final diff passed Rust formatting, 63 VOW
scenarios, 98 observability tests, three conformance tests, nine Scryfall
checks and 643 library tests.

Rebuilt and installed the CPython 3.13 release extension. The public API
check and 292 Python tests passed, including the pinned pilot, saved
decision-memory inputs, Academy experience protocol and retained navigation
positions. Academy type checking and all ten history text tests passed.

At the final sync to `664509d7c`, Rust formatting and the diff whitespace
check passed, along with 47 VOW scenarios, 98 observability tests, three
catalog conformance tests, seven Experience protocol tests and 20 semantic
conformance tests. Academy type checking and 16 history and protocol tests
passed. The performance comparison above still identifies the commits it
measured.

The previous published head failed CI on earlier v11 observation archives
and the training drift fixture. The archive reader now restores the
historical player widths with zero day/night flags. The drift fixture
changes relative legal logits directly. Rebuilt the CPython 3.13 extension.
Focused replay parity, pinned pilot and protocol checks passed (69 passed,
one skipped), as did the archive and numerical-health suites after the
fixes (67 passed, five skipped).

---

## Ship-review steer · 2026-12-02

Acting on `scratch/concept-review-simplicity.md` per the steer: cut #1, #3–#9,
keep #2 (keyword mirror). No new concept-review slices; new findings go to
`scratch/questions.md`.

- **Pass A — cuts: built.** #1 graveyard-exile mana abilities and the coupled
  delve/forage search are gone (`mana.rs`, `mana/*` back to main;
  `mana_parts()` rejects `exile_from_graveyard`); Wolfrider keeps its ordinary
  activation cost, batch exile on payment and the `graveyard_payers`
  exclusion. #3 decision-memory day/night columns, `HistoryKind::DayNight`,
  `DecisionContext.day_night`, LLM `time:`/history rows and the MemoryStore
  refactor reverted. #4 VOW stress suite removed. #5 synthetic tests removed
  (bite tests collapsed into one). #6 night entry reads the card's own
  Daybound. #7 transform-observer index removed (NONE filter kept). #8
  `TriggerCondition::DayNightChanges` removed. #9 `Transforms.into` removed.
- **Pass B — CI green after sync (done, 2026-12-02):** conformance evidence
  `evidence-vow-day-night.json`, authored authority/parity receipts
  (`-vow-day-night`; 174 Commands, presentation hashes unchanged),
  observation-contract `is_day`/`is_night` columns, Academy fixtures and tour.
  Only state hashes and definition ids moved. Ragnarok id and decision-surface
  digest tests passed without edits after the sync. Engine Budget deferred to
  CI (passed at 302b6c0ee). `test_recent_events` fixed in 2ab37413f.

## 6. Invariants & Guardrails

- **Complete offers:** Never cap `SelectCards`, `ExileFromGraveyard`, or multi-clause `TargetClause` legal offers; rely on existing interchangeable-object folding (`flow/interchangeable.rs`).
- **Frozen input versions:** Keep v11 unchanged; only append `player` columns (`is_day`, `is_night`) and `turn_state` column (`cards_discarded`) so saved checkpoints and pinned pilots slice their existing prefixes cleanly.
- **Patch-clean public API:** Only non-breaking addition (`Turn.day_night: str | None`) in `managym/__init__.pyi`, recorded with `uv run python scripts/public_api.py record`.
- **Viewer privacy & determinism:** No hidden-zone leakage in `Reveal` + `SelectCards` (Revealing Eye), `LookAndSelect` (Wildsong Howler), or `ExiledCardPlayed` (Voltaic Visionary); `GameState::day_night`, `TurnState::previous_turn_active_spells`, and `PlayerTurnHistory::cards_discarded` all participate in `state/hash.rs`.
- **Clean tree on step exit:** Commit `scratch/plan.md` before finishing this step.

## Ship-review answer · 2026-12-03

Jack Heart, to questions 1 (a/b/c) and the instruction to file: "b, start both tasks."
Filed and started as children of MTG-577: MTG-675 (cost payment order and
entering face, findings f1+f2) and MTG-676 (bargain permissions, f3). f4
(recipient damage lookup) dropped as recommended. Question 2 (delivery) not
yet answered.
